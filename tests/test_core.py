import numpy as np
import pandas as pd
import pytest

from src.core import DATE, TARGET, columns, daily, features, one_row, scaler_fit, split
from src.synthetic import generate


@pytest.fixture
def series():
    return pd.Series(np.arange(3000,dtype=float)+100, index=pd.date_range('2018-01-01', periods=3000))


@pytest.mark.parametrize('delay',[0,180])
def test_temporal_split(series,delay):
    train,val,test=split(features(series,delay),delay)
    assert train.index[-1]+pd.Timedelta(days=delay)<val.index[0]
    assert val.index[-1]+pd.Timedelta(days=delay)<test.index[0]


@pytest.mark.parametrize('delay',[0,180])
def test_lag_and_rolling(series,delay):
    t=series.index[500]
    row=one_row(series,t,delay).iloc[0]
    end=t-pd.Timedelta(days=delay+1)
    assert row.lag_recent==series.loc[end]
    assert row.lag_season==series.loc[t-pd.Timedelta(days=7 if delay==0 else 364)]
    assert row.rolling_7==series.loc[end-pd.Timedelta(days=6):end].mean()
    assert row.rolling_14==series.loc[end-pd.Timedelta(days=13):end].mean()
    assert row.latest_feature_date+pd.Timedelta(days=delay)<=row.issue_date


@pytest.mark.parametrize('delay',[0,180])
def test_future_data_invariance_and_positive_control(series,delay):
    t=series.index[600]
    cutoff=t-pd.Timedelta(days=delay+1)
    changed=series.copy(); changed.loc[changed.index>cutoff]+=999999
    pd.testing.assert_frame_equal(one_row(series,t,delay),one_row(changed,t,delay))
    assert series.rolling(7).mean().loc[t]!=changed.rolling(7).mean().loc[t]


@pytest.mark.parametrize('delay',[0,180])
def test_training_serving_consistency(series,delay):
    t=series.index[600]
    pd.testing.assert_frame_equal(features(series,delay).loc[[t]].drop(columns='y'),one_row(series,t,delay),check_freq=False)


def test_scaler_train_only(series):
    tr,va,te=split(features(series),0)
    cols=columns(0)
    initial=scaler_fit(tr[cols])
    va=va.copy(); te=te.copy(); va.loc[:,cols]+=100000; te.loc[:,cols]+=100000
    assert scaler_fit(tr[cols])==initial
    assert scaler_fit(pd.concat([tr,va,te])[cols])!=initial


@pytest.mark.parametrize('issue',['negative','missing','duplicate','bad_date','missing_column','nan'])
def test_invalid_data(tmp_path,issue):
    p=tmp_path/'data.csv'; generate(p,30); df=pd.read_csv(p)
    if issue=='negative': df.loc[0,TARGET]=-1
    elif issue=='missing': df=df.drop(5)
    elif issue=='duplicate': df.loc[1,DATE]=df.loc[0,DATE]
    elif issue=='bad_date': df.loc[0,DATE]='bad'
    elif issue=='missing_column': df=df.drop(columns=TARGET)
    elif issue=='nan': df.loc[0,TARGET]=np.nan
    df.to_csv(p,index=False)
    with pytest.raises(ValueError): daily(p)


def test_missing_required_history(series):
    with pytest.raises(ValueError): one_row(series.iloc[:100],series.index[500],0)


@pytest.mark.parametrize('delay',[0,180])
def test_small_calendar_gap_preserved(tmp_path, series, delay):
    missing=series.index[1000:1003]
    path=tmp_path/'gaps.csv'
    observed=series.drop(missing)
    pd.DataFrame({DATE:observed.index,TARGET:observed.values}).to_csv(path,index=False)
    with pytest.raises(ValueError,match='Missing 3'):
        daily(path)
    s=daily(path,allow_missing=True)
    assert s.index.equals(series.index)
    assert s.loc[missing].isna().all()
    f=features(s,delay)
    assert not f.index.isin(missing).any()
    affected=missing[-1]+pd.Timedelta(days=delay+1)
    assert affected not in f.index
    with pytest.raises(ValueError,match='Insufficient historical window'):
        one_row(s,affected,delay)
    t=missing[-1]+pd.Timedelta(days=delay+15)
    pd.testing.assert_frame_equal(f.loc[[t]].drop(columns='y'),one_row(s,t,delay),check_freq=False)
    assert f.loc[t,'lag_recent']==series.loc[t-pd.Timedelta(days=delay+1)]


def test_excessive_calendar_gaps_block(tmp_path,series):
    observed=series.drop(series.index[100:150])
    path=tmp_path/'gaps.csv'
    pd.DataFrame({DATE:observed.index,TARGET:observed.values}).to_csv(path,index=False)
    with pytest.raises(ValueError,match='Missing 50'):
        daily(path,allow_missing=True)
