import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATE = 'dt'
TARGET = 'reported_trips_started'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False), encoding='utf-8')


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


MAX_MISSING_FRACTION = 0.01


def daily(path, allow_missing=False):
    raw = pd.read_csv(path, encoding='utf-8-sig')
    raw.columns = raw.columns.str.strip().str.lower()
    if not {DATE, TARGET}.issubset(raw.columns):
        raise ValueError(f'Required columns: {DATE}, {TARGET}; found {list(raw.columns)}')
    dates = pd.to_datetime(raw[DATE], errors='coerce', utc=True).dt.tz_localize(None).dt.normalize()
    counts = pd.to_numeric(raw[TARGET], errors='coerce')
    if dates.isna().any() or counts.isna().any() or not np.isfinite(counts).all():
        raise ValueError('Invalid or missing date/count')
    if (counts < 0).any() or (counts % 1 != 0).any():
        raise ValueError('Trip counts must be nonnegative integers')
    if dates.duplicated().any():
        raise ValueError('Duplicate dates: verify source grain; do not blindly sum')
    s = pd.Series(counts.to_numpy(dtype=float), index=pd.DatetimeIndex(dates), name='trips').sort_index()
    if s.empty:
        raise ValueError('Empty input')
    expected = pd.date_range(s.index.min(), s.index.max(), freq='D')
    missing = expected.difference(s.index)
    if len(missing):
        if not allow_missing or len(missing) / len(expected) > MAX_MISSING_FRACTION:
            raise ValueError(f'Missing {len(missing)} calendar dates; examples {list(missing[:5])}')
        s = s.reindex(expected)  # Keep gaps as NaN; do not invent counts.
    return s


def gap_summary(s):
    missing = s.index[s.isna()]
    return {'observed_days': int(s.notna().sum()), 'calendar_days': len(s),
            'missing_days': len(missing), 'missing_fraction': len(missing) / len(s),
            'missing_dates': [str(d.date()) for d in missing],
            'policy': 'Reindex daily; exclude incomplete target/history windows; no imputation',
            'max_missing_fraction': MAX_MISSING_FRACTION}


def columns(delay, enhanced=True):
    base = ['lag_recent', 'lag_season', 'dow_sin', 'dow_cos', 'year_sin', 'year_cos']
    return base + (['rolling_7', 'rolling_14'] if enhanced else [])


def calendar(index):
    dow = 2 * np.pi * index.dayofweek / 7
    year = 2 * np.pi * (index.dayofyear - 1) / 365.25
    return {'dow_sin': np.sin(dow), 'dow_cos': np.cos(dow), 'year_sin': np.sin(year), 'year_cos': np.cos(year)}


def features(s, delay=0, require_label=True):
    if delay < 0 or delay >= 364:
        raise ValueError('delay must be between 0 and 363')
    # Forecast issued at end of t-1. A record from d is assumed available end of d+delay.
    recent = delay + 1
    season = 7 if delay < 7 else 364
    frame = pd.DataFrame(index=s.index)
    frame['lag_recent'] = s.shift(recent)
    frame['lag_season'] = s.shift(season)
    frame['rolling_7'] = s.shift(recent).rolling(7).mean()
    frame['rolling_14'] = s.shift(recent).rolling(14).mean()
    for k, v in calendar(s.index).items():
        frame[k] = v
    frame['y'] = s
    frame['latest_feature_date'] = frame.index - pd.Timedelta(days=recent)
    frame['issue_date'] = frame.index - pd.Timedelta(days=1)
    return frame.dropna(subset=columns(delay) + (['y'] if require_label else []))


def split(frame, delay, train_fraction=.7, validation_fraction=.15):
    if not 0 < train_fraction < train_fraction + validation_fraction < 1:
        raise ValueError('Invalid fractions')
    n = len(frame)
    a, b = int(n * train_fraction), int(n * (train_fraction + validation_fraction))
    if a < 1 or b <= a or b >= n:
        raise ValueError('Insufficient samples for chronological split')
    train, val, test = frame.iloc[:a], frame.iloc[a:b], frame.iloc[b:]
    # Labels used for fit must be available at first validation issue; labels used for
    # selection must be available at first test issue. Remove embargoed target dates.
    train = train.loc[train.index + pd.Timedelta(days=delay) <= val.index[0] - pd.Timedelta(days=1)]
    val = val.loc[val.index + pd.Timedelta(days=delay) <= test.index[0] - pd.Timedelta(days=1)]
    if min(map(len, (train, val, test))) < 20:
        raise ValueError('Insufficient samples after availability embargo; need longer history or adjusted split')
    return train, val, test


def one_row(s, target_date, delay):
    t = pd.Timestamp(target_date).normalize()
    issue = t - pd.Timedelta(days=1)
    cutoff = issue - pd.Timedelta(days=delay)
    # Physically discard all unavailable observations before building input.
    history = s.loc[:cutoff]
    if history.empty or history.index[-1] != cutoff:
        raise ValueError(f'Required historical observation unavailable: {cutoff.date()}')
    idx = pd.date_range(history.index[0], t, freq='D')
    extended = history.reindex(idx)
    frame = features(extended, delay, require_label=False)
    if t not in frame.index:
        raise ValueError('Insufficient historical window')
    return frame.loc[[t]].drop(columns='y')


def scaler_fit(x):
    return {'mean': x.mean(axis=0).to_dict(), 'std': x.std(axis=0, ddof=0).replace(0, 1).to_dict()}


def scale(x, params):
    return ((x - pd.Series(params['mean'])) / pd.Series(params['std'])).loc[:, x.columns].to_numpy(dtype='float32')


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {'mae': float(np.mean(abs(y-p))), 'rmse': float(np.sqrt(np.mean((y-p)**2))),
            'wape': float(np.sum(abs(y-p))/np.sum(abs(y))) if np.sum(abs(y)) else None}


def info(frame):
    return {'start': str(frame.index[0].date()), 'end': str(frame.index[-1].date()), 'rows': len(frame)}
