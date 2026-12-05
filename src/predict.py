import argparse
import time
from pathlib import Path

import pandas as pd

from src.core import daily, dump, load_json, one_row, sha
from src.train import get_keras, neural_predict


def predict(data, artifact, dates, output=None):
    artifact = Path(artifact)
    manifest = load_json(artifact/'manifest.json')
    for name, digest in load_json(artifact/'artifact_hashes.json').items():
        if sha(artifact/name) != digest:
            raise ValueError(f'Artifact integrity mismatch: {name}')
    meta = load_json(artifact/(manifest['selected']+'.json'))
    s = daily(data, allow_missing=True)
    model = None
    if meta['type']=='keras':
        keras = get_keras()
        model = keras.models.load_model(artifact/meta['model_file'], compile=False)
    rows = []
    for t in dates:
        start = time.perf_counter()
        date = pd.Timestamp(t).normalize()
        issue = date - pd.Timedelta(days=1)
        if issue < pd.Timestamp(manifest['model_ready_date']):
            raise ValueError('Model is not available at this historical issue date')
        row = one_row(s, date, manifest['delay_days'])
        x = row[meta['features']]
        value = float(x.lag_season.iloc[0]) if model is None else float(neural_predict(model,x,meta)[0])
        rows.append({'forecast_date':str(date.date()), 'issue_date':str(issue.date()), 'latest_feature_date':str(row.latest_feature_date.iloc[0].date()),
                     'predicted_trips':round(value,3), 'model_version':manifest['version'], 'model':meta['name'], 'data_kind':manifest['data_kind'],
                     'latency_ms':round((time.perf_counter()-start)*1000,3)} | {f'feature_{k}':float(v) for k,v in x.iloc[0].items()})
    result = pd.DataFrame(rows)
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(path,index=False)
    return result


def main():
    p = argparse.ArgumentParser(description='Independent batch inference; never retrains')
    p.add_argument('--data',required=True)
    p.add_argument('--artifact',required=True)
    p.add_argument('--date',help='Forecast target date YYYY-MM-DD')
    p.add_argument('--start',help='First forecast date inclusive')
    p.add_argument('--end',help='Last forecast date inclusive')
    p.add_argument('--output',default='outputs/predictions.csv')
    a=p.parse_args()
    if a.date and not (a.start or a.end):
        dates=[a.date]
    elif a.start and a.end and not a.date:
        dates=pd.date_range(a.start,a.end)
        if len(dates)==0:
            p.error('Empty date range')
    else:
        p.error('Use --date or --start and --end')
    try:
        result=predict(a.data,a.artifact,dates,a.output)
    except (ValueError, OSError) as e:
        dump(Path(a.output).with_suffix('.error.json'),{'status':'BLOCKED','error':str(e),'action':'Investigate source/schema/artifact; do not publish prediction'})
        raise SystemExit(f'PREDICTION BLOCKED: {e}') from e
    print(result[['forecast_date','latest_feature_date','predicted_trips','model_version']].to_string(index=False))


if __name__=='__main__':
    main()
