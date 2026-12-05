"""Run real code in separate demo steps, using a previously trained artifact."""
import argparse
from pathlib import Path

import pandas as pd
import numpy as np

from src.core import DATE, TARGET, daily, dump, features, gap_summary, load_json, one_row, split
from src.monitor import monitor
from src.predict import predict
from src.report import report


def run(step, data, artifact, output):
    artifact, output = Path(artifact), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    m=load_json(artifact/'manifest.json')
    delay=m['delay_days']
    s=daily(data, allow_missing=True)
    eligible=pd.DatetimeIndex(pd.read_csv(artifact/'test_predictions.csv')['date'])
    dates=None
    for start in eligible:
        candidate=pd.date_range(start, periods=21, freq='D')
        if candidate.isin(eligible).all() and pd.notna(s.rolling(7).mean().get(start)):
            dates=candidate
            break
    if dates is None:
        raise ValueError('No contiguous 21-day eligible test window for demo')
    t=dates[0]
    if step=='validate':
        print('DATA QUALITY:', gap_summary(s))
        parts=split(features(s,delay),delay,m['config']['train_fraction'],m['config']['validation_fraction'])
        for name,part in zip(['TRAIN','VALIDATION','TEST'],parts):
            print(f'{name}: {part.index[0].date()} through {part.index[-1].date()} | {len(part)} samples')
        assert parts[0].index[-1]+pd.Timedelta(days=delay)<parts[1].index[0]
        assert parts[1].index[-1]+pd.Timedelta(days=delay)<parts[2].index[0]
        print('PASS: chronological separation and label availability embargo')
    elif step=='leakage':
        cutoff=t-pd.Timedelta(days=delay+1)
        before=one_row(s,t,delay)
        changed=s.copy(); changed.loc[changed.index>cutoff]+=900000
        path=output/'future_tampered.csv'
        pd.DataFrame({DATE:changed.dropna().index,TARGET:changed.dropna().values.astype(int)}).to_csv(path,index=False)
        after=one_row(changed,t,delay)
        pd.testing.assert_frame_equal(before,after)
        p1=predict(data,artifact,[t]).predicted_trips.iloc[0]
        p2=predict(path,artifact,[t]).predicted_trips.iloc[0]
        assert np.isclose(p1,p2,rtol=0,atol=0.001)
        wrong_before=s.rolling(7).mean().loc[t]
        wrong_after=changed.rolling(7).mean().loc[t]
        assert wrong_before!=wrong_after
        evidence={'target':str(t.date()),'latest_allowed':str(cutoff.date()),'unavailable_rows_changed':int((s.index>cutoff).sum()),'prediction_before':float(p1),'prediction_after':float(p2),'incorrect_target_inclusive_rolling_before':float(wrong_before),'incorrect_target_inclusive_rolling_after':float(wrong_after),'status':'PASS'}
        dump(output/'leakage.json',evidence)
        print('LEAKAGE TEST:',evidence)
        print('PASS: safe features and frozen prediction unchanged; intentionally leaky rolling feature changed')
    elif step=='predict':
        result=predict(data,artifact,dates,output/'predictions.csv')
        print(result[['forecast_date','latest_feature_date','predicted_trips','model_version']].head().to_string(index=False))
        print(f'Batch saved: {len(result)} predictions')
    elif step=='monitor':
        forecast=output/'predictions.csv'
        if not forecast.exists():
            predict(data,artifact,dates,forecast)
        normal=monitor(data,artifact,forecast)
        dump(output/'monitor_normal.json',normal)
        print('NORMAL INPUT:',normal)
        # Generate a genuinely changed input file, execute inference, and monitor its features.
        changed=s.copy()
        # A large additive count shift ensures a deterministic, visible monitoring incident.
        changed+=int(10*max(m['reference']['feature_std'].values())+abs(s.mean()))
        shifted=output/'shifted_input.csv'
        pd.DataFrame({DATE:changed.dropna().index,TARGET:changed.dropna().values.astype(int)}).to_csv(shifted,index=False)
        shift_pred=output/'shifted_predictions.csv'
        predict(shifted,artifact,dates,shift_pred)
        drift=monitor(shifted,artifact,shift_pred)
        drift['simulated_incident']='shifted_input_then_inference'
        dump(output/'monitor_drift.json',drift)
        print('SHIFTED INPUT:',drift)
        assert drift['status']=='ALERT'
        invalid=s.copy(); invalid.iloc[-1]=-10
        bad=output/'invalid_input.csv'
        pd.DataFrame({DATE:invalid.dropna().index,TARGET:invalid.dropna().values.astype(int)}).to_csv(bad,index=False)
        try:
            predict(bad,artifact,dates[:1])
        except ValueError as e:
            print('INVALID INPUT: prediction BLOCKED:',e)
        else:
            raise AssertionError('Invalid input should have been blocked')
        blocked=monitor(bad,artifact,forecast)
        dump(output/'monitor_invalid.json',blocked)
        assert blocked['status']=='BLOCKED'
        delayed=monitor(data,artifact,forecast,as_of=str((dates[-1]+pd.Timedelta(days=delay)).date()))
        dump(output/'monitor_labels.json',delayed)
        print('LABELS ARRIVED:',delayed['label_evaluation'])
    elif step=='report':
        report(artifact,output)
    else:
        raise ValueError(step)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('step',choices=['validate','leakage','predict','monitor','report','all'])
    p.add_argument('--data',required=True)
    p.add_argument('--artifact',required=True)
    p.add_argument('--output',default='outputs/demo')
    a=p.parse_args()
    steps=['validate','leakage','predict','monitor','report'] if a.step=='all' else [a.step]
    for step in steps:
        print('\n=== '+step.upper()+' ===')
        run(step,a.data,a.artifact,a.output)


if __name__=='__main__':
    main()
