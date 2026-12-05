import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.core import daily, dump, gap_summary, load_json, metrics


def monitor(data, artifact, predictions, as_of=None, incident='none'):
    m=load_json(Path(artifact)/'manifest.json')
    c=m['config']
    alerts=[]
    def alert(signal, value, action):
        alerts.append({'signal':signal,'value':value,'action':action})
    try:
        s=daily(data, allow_missing=True)
    except ValueError as e:
        return {'status':'BLOCKED','data_kind':m['data_kind'],'alerts':[{'signal':'data_quality','value':str(e),'action':'Reject data; investigate upstream'}]}
    quality = gap_summary(s)
    if quality['missing_days']:
        alert('missing_calendar_dates', quality['missing_dates'], 'Investigate upstream; exclude incomplete windows and labels')
    df=pd.read_csv(predictions)
    if df.empty or df.model_version.astype(str).ne(m['version']).any() or df.forecast_date.duplicated().any():
        raise ValueError('Invalid forecast file or model version mismatch')
    if not np.isfinite(df[['predicted_trips','latency_ms']]).all().all() or (df[['predicted_trips','latency_ms']]<0).any().any():
        raise ValueError('Invalid forecast or latency')
    if incident=='drift':
        # Deliberate synthetic shift to recorded count-based features, not real observations.
        for k in m['reference']['feature_mean']:
            if k.startswith(('lag','rolling')):
                df['feature_'+k]+=5*m['reference']['feature_std'][k]
    drift={}
    if len(df)>=c['min_drift_samples']:
        for k,mu in m['reference']['feature_mean'].items():
            if not k.startswith(('lag','rolling')):
                continue
            vals=df['feature_'+k]
            if not np.isfinite(vals).all():
                raise ValueError('Invalid monitored features')
            z=abs(float(vals.mean())-mu)/m['reference']['feature_std'][k]
            drift[k]=z
            if z>c['drift_threshold']:
                alert('feature_mean_shift:'+k,z,'Investigate upstream / seasonality; assess retraining after labels arrive')
    latency=float(df.latency_ms.quantile(.95))
    if latency>c['latency_ms_threshold']:
        alert('p95_prediction_latency_ms',latency,'Investigate serving resources and batch runtime')
    evaluation=None
    if as_of:
        dates=pd.to_datetime(df.forecast_date)
        eligible=(dates+pd.Timedelta(days=m['delay_days'])<=pd.Timestamp(as_of)) & dates.isin(s.dropna().index)
        if eligible.any():
            actual=s.reindex(pd.DatetimeIndex(dates[eligible])).to_numpy()
            evaluation=metrics(actual,df.loc[eligible,'predicted_trips']) | {'label_count':int(eligible.sum())}
            if evaluation['mae']>c['mae_ratio_threshold']*m['reference']['validation_mae']:
                alert('mae_degradation',evaluation['mae'],'Investigate errors; compare challenger; retrain only after validation')
    return {'status':'ALERT' if alerts else 'NORMAL','data_kind':m['data_kind'],'simulated_incident':incident,'rows':len(df),
            'data_quality':'PASS_WITH_GAPS' if quality['missing_days'] else 'PASS', 'gap_summary': quality, 'mean_shift_z':drift,'drift_evaluated':len(df)>=c['min_drift_samples'],
            'p95_latency_ms':latency,'prediction_mean':float(df.predicted_trips.mean()),'label_evaluation':evaluation,
            'label_as_of':as_of,'alerts':alerts,'thresholds':{k:c[k] for k in ['drift_threshold','mae_ratio_threshold','min_drift_samples','latency_ms_threshold']}}


def main():
    p=argparse.ArgumentParser(description='Batch data quality, drift, latency and delayed-label monitoring')
    for name in ['data','artifact','predictions']:
        p.add_argument('--'+name,required=True)
    p.add_argument('--as-of',help='Label availability cutoff date; omit for unlabeled monitoring')
    p.add_argument('--incident',choices=['none','drift'],default='none')
    p.add_argument('--output',default='outputs/monitor.json')
    a=p.parse_args()
    report=monitor(a.data,a.artifact,a.predictions,a.as_of,a.incident)
    dump(a.output,report)
    print('MONITOR:',report)
    if report['status']=='BLOCKED':
        raise SystemExit(2)


if __name__=='__main__':
    main()
