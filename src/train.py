import argparse
import os
import platform
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from src.core import columns, daily, dump, features, gap_summary, info, load_json, metrics, scale, scaler_fit, sha, split


def get_keras():
    os.environ.setdefault('KERAS_BACKEND', 'tensorflow')
    import keras
    return keras


def neural_predict(model, x, meta):
    z = model.predict(scale(x, meta['scaler']), verbose=0).reshape(-1)
    return np.maximum(0, z * meta['y_std'] + meta['y_mean'])


def train(data, output, config, delay, kind, use_mlflow=False):
    start = time.perf_counter()
    keras = get_keras()
    keras.utils.set_random_seed(config['seed'])
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output directory is not empty. Use a new directory for versioned runs.')
    output.mkdir(parents=True, exist_ok=True)
    s = daily(data, allow_missing=True)
    frame = features(s, delay)
    tr, va, te = split(frame, delay, config['train_fraction'], config['validation_fraction'])
    version = uuid.uuid4().hex[:12]
    split_info = {'train': info(tr), 'validation': info(va), 'test': info(te)}
    ready = va.index[-1] + pd.Timedelta(days=delay)
    common = {'version': version, 'delay_days': delay, 'data_kind': kind, 'data_sha256': sha(data),
              'source_file': str(data), 'backend': keras.backend.backend(), 'keras_version': keras.__version__,
              'python_version': platform.python_version(), 'config': config, 'splits': split_info,
              'code_sha256': {p.name: sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
              'data_quality': gap_summary(s) | {'eligible_feature_rows': len(frame), 'excluded_rows': len(s)-len(frame)},
              'model_ready_date': str(ready.date()), 'source_date_range': {'start': str(s.index.min().date()), 'end': str(s.index.max().date()), 'rows': len(s)},
              'feature_availability_rule': 'source date + delay <= target date - 1; final revised snapshot, simulated availability'}
    print('DATA QUALITY:', 'PASS WITH GAPS' if s.isna().any() else 'PASS', gap_summary(s))
    print('ELIGIBLE FEATURE/LABEL ROWS:', len(frame), '| excluded (warm-up or missing):', len(s)-len(frame))
    print('CHRONOLOGICAL SPLITS:', split_info)
    print('MODEL READY (simulated):', ready.date())
    runs = []
    baseline = {'name': 'seasonal_naive', 'type': 'baseline', 'features': ['lag_season'],
                'season_lag_days': 7 if delay < 7 else 364}
    baseline['validation'] = metrics(va.y, va.lag_season)
    baseline['training'] = metrics(tr.y, tr.lag_season)
    runs.append(baseline)
    for name, enhanced, widths in [('mlp_basic', False, [32]), ('mlp_enhanced', True, [64, 32])]:
        keras.utils.set_random_seed(config['seed'])
        cols = columns(delay, enhanced)
        scaler = scaler_fit(tr[cols])
        y_mean = float(tr.y.mean())
        y_std = float(tr.y.std(ddof=0)) or 1.
        meta = {'name': name, 'type': 'keras', 'features': cols, 'scaler': scaler, 'y_mean': y_mean,
                'y_std': y_std, 'layers': widths, 'optimizer': 'Adam', 'loss': 'mse', 'model_file': f'{name}.keras'}
        model = keras.Sequential([keras.layers.Input((len(cols),))] + [keras.layers.Dense(w, activation='relu') for w in widths] + [keras.layers.Dense(1)])
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        history = model.fit(scale(tr[cols], scaler), ((tr.y-y_mean)/y_std).to_numpy(dtype='float32'),
                            validation_data=(scale(va[cols], scaler), ((va.y-y_mean)/y_std).to_numpy(dtype='float32')),
                            epochs=config['epochs'], batch_size=config['batch_size'], shuffle=False, verbose=0,
                            callbacks=[keras.callbacks.EarlyStopping(monitor='val_mae', patience=config['patience'], restore_best_weights=True)])
        model.save(output / meta['model_file'])
        meta['epochs_run'] = len(history.history['loss'])
        meta['history'] = {k: [float(x) for x in v] for k, v in history.history.items()}
        meta['training'] = metrics(tr.y, neural_predict(model, tr[cols], meta))
        meta['validation'] = metrics(va.y, neural_predict(model, va[cols], meta))
        runs.append(meta)
        print(f'{name}: validation MAE {meta["validation"]["mae"]:,.1f}')
    # Lock selection using validation only. No test metrics for nonselected runs.
    winner = min(runs, key=lambda r: r['validation']['mae'])
    print('SELECTED BEFORE TEST:', winner['name'])
    dump(output/'selection.json', {'selected': winner['name'], 'criterion': 'lowest validation MAE', 'validation_metrics': {r['name']:r['validation'] for r in runs}})
    for r in runs:
        dump(output / (r['name']+'.json'), r)
    def predict(frame):
        if winner['type'] == 'baseline':
            return frame.lag_season.to_numpy()
        model = keras.models.load_model(output / winner['model_file'], compile=False)
        return neural_predict(model, frame[winner['features']], winner)
    pred = predict(te)
    test_metrics = metrics(te.y, pred)
    evaluation = pd.DataFrame({'date': te.index, 'actual': te.y.to_numpy(), 'prediction': pred})
    evaluation['absolute_error'] = abs(evaluation.actual-evaluation.prediction)
    evaluation['slice'] = np.where(evaluation.date.dt.dayofweek >= 5, 'weekend', 'weekday')
    evaluation.to_csv(output/'test_predictions.csv', index=False)
    slices = {k: metrics(v.actual, v.prediction) | {'rows':len(v)} for k,v in evaluation.groupby('slice')}
    # Reference distribution for monitoring is training-only.
    reference = {'feature_mean': tr[winner['features']].mean().to_dict(),
                 'feature_std': tr[winner['features']].std(ddof=0).replace(0,1).to_dict(),
                 'validation_mae': winner['validation']['mae']}
    manifest = common | {'selected': winner['name'], 'test': test_metrics, 'slices': slices, 'reference': reference,
                         'training_seconds': time.perf_counter()-start, 'runs': [{k:r[k] for k in ['name','type','features','training','validation']} for r in runs]}
    dump(output/'manifest.json', manifest)
    dump(output/'artifact_hashes.json', {p.name:sha(p) for p in output.iterdir() if p.is_file()})
    if use_mlflow:
        import mlflow
        mlflow.set_tracking_uri(Path('mlruns').resolve().as_uri())
        mlflow.set_experiment(f'Toronto-PTC-{kind}-delay-{delay}')
        for r in runs:
            with mlflow.start_run(run_name=r['name']+'-'+version):
                mlflow.log_params({'delay_days':delay, 'data_sha256':common['data_sha256'], 'backend':common['backend'], 'features':','.join(r['features']), 'seed':config['seed'], 'epochs':config['epochs'], 'selected':r is winner})
                mlflow.log_metrics({f'{phase}_{k}':v for phase in ('training','validation') for k,v in r[phase].items() if v is not None})
                mlflow.log_artifact(str(output/(r['name']+'.json')))
                if r['type']=='keras':
                    mlflow.log_artifact(str(output/r['model_file']))
                if r is winner:
                    mlflow.log_metrics({f'test_{k}':v for k,v in test_metrics.items() if v is not None})
                    mlflow.log_artifact(str(output/'manifest.json'))
    print('HELD-OUT TEST:', test_metrics)
    return manifest


def main():
    p = argparse.ArgumentParser(description='Automated validated training and evaluation')
    p.add_argument('--data', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--kind', choices=['official','synthetic'], required=True, help='Explicit data provenance declaration')
    p.add_argument('--config', default='configs/default.json')
    p.add_argument('--delay', type=int, default=0)
    p.add_argument('--epochs', type=int)
    p.add_argument('--mlflow', action='store_true')
    a = p.parse_args()
    config = load_json(a.config)
    if a.epochs is not None:
        config['epochs'] = a.epochs
    sidecar = Path(a.data).with_suffix('.source.json')
    if sidecar.exists():
        provenance = load_json(sidecar)
        if provenance['kind'] != a.kind or provenance['sha256'] != sha(a.data):
            raise ValueError('Provenance mismatch; use original file or correct declaration')
    elif a.kind == 'official':
        print('WARNING: official data provenance self-declared; verify source and preserve raw CSV.')
    train(a.data, a.output, config, a.delay, a.kind, a.mlflow)


if __name__ == '__main__':
    main()
