import os
from pathlib import Path

import pandas as pd
import pytest

from src.core import load_json
from src.demo import run
from src.predict import predict
from src.synthetic import generate
from src.train import train


@pytest.mark.integration
@pytest.mark.parametrize('gap',[False,True])
def test_end_to_end(tmp_path,gap):
    # Explicit alternative backend can be used for a smoke test; normal CI uses TensorFlow.
    os.environ.setdefault('KERAS_BACKEND','tensorflow')
    p=tmp_path/'data.csv'; generate(p,400)
    if gap:
        pd.read_csv(p).drop(index=[50,51,52]).to_csv(p,index=False)
    config=load_json(Path(__file__).parents[1]/'configs/default.json'); config['epochs']=2
    artifact=tmp_path/'run'; output=tmp_path/'demo'
    m=train(p,artifact,config,0,'synthetic')
    assert len(m['runs'])==3 and m['test']['mae']>=0
    assert (artifact/'mlp_basic.keras').exists()
    for step in ['validate','leakage','predict','monitor','report']:
        run(step,p,artifact,output)
    assert load_json(output/'leakage.json')['status']=='PASS'
    assert load_json(output/'monitor_drift.json')['status']=='ALERT'
    if gap:
        assert m['data_quality']['missing_days']==3
        assert load_json(output/'monitor_normal.json')['data_quality']=='PASS_WITH_GAPS'
    assert load_json(output/'monitor_invalid.json')['status']=='BLOCKED'
    assert (output/'dashboard.html').exists()
    with pytest.raises(ValueError,match='Model is not available'):
        predict(p,artifact,[pd.Timestamp(m['model_ready_date'])])
