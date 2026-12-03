"""Tests use isolated synthetic fixtures, never overwrite project models or call APIs."""
import numpy as np
import pandas as pd
import pytest
import joblib
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from workspace import core as c
from workspace.report import generate

@pytest.fixture
def trained(tmp_path, monkeypatch):
    rng=np.random.default_rng(42)
    x=pd.DataFrame({k:rng.uniform(0,hi,80) for k,hi in zip(c.FEATURES,[10,2000,8,50,30,100])})
    x['daily_usage_liters']+=100
    y=(x.leakage_signals>5).astype(int)
    m=RandomForestClassifier(n_estimators=10,random_state=42).fit(x,y)
    a=IsolationForest(n_estimators=10,random_state=42).fit(x[y==0])
    (tmp_path/'models').mkdir()
    joblib.dump(m,tmp_path/'models'/'water_risk_model.joblib')
    joblib.dump(a,tmp_path/'models'/'anomaly_model.joblib')
    monkeypatch.setattr(c,'ROOT',tmp_path)
    return x

def test_validation():
    v=dict(zip(c.FEATURES,[2,450,3,5,1,15])); assert c.inputs(v).shape==(1,6)
    v['night_flow_liters']=451
    with pytest.raises(ValueError): c.inputs(v)

def test_prediction_and_anomaly(trained):
    cls,score=c.risk(trained.iloc[0].to_dict()); assert cls in (0,1) and 0<=score<=100
    out=c.anomalies(trained.head(5)); assert set(out.anomaly_prediction)<= {-1,1}
    assert np.isfinite(out.anomaly_score).all()

def test_shap_local_global(trained):
    for x in (trained.head(1),trained.head(20)):
        ex,p=c.explain(x); assert ex.values.shape==x.shape
        np.testing.assert_allclose(ex.base_values+ex.values.sum(axis=1),p,atol=1e-4)

def test_batch_validation(trained):
    x=trained.head(5).copy(); x.iloc[0,0]=-1
    clean,bad=c.valid_rows(x); assert len(clean)==4 and bad==1

def test_pdf_with_models(trained):
    r=c.assess('Test location',trained.iloc[0].to_dict()); pdf=generate(r,True,True)
    assert pdf.startswith(b'%PDF') and len(pdf)>1000
    try: from pypdf import PdfReader
    except ImportError: return
    from io import BytesIO
    text=' '.join(p.extract_text() or '' for p in PdfReader(BytesIO(pdf)).pages)
    assert 'Test location' in text and 'Explained score' in text and 'Decision score' in text

def test_local_guidance():
    assert 'SHAP' in c.fallback('Explain SHAP',{})
    assert '85.00%' in c.fallback('Explain my risk',{'risk':{'risk_level':'Higher review priority','risk_score':85,'recommendations':['Verify readings.']}})

def test_public_defaults(monkeypatch):
    monkeypatch.setattr(c,'config',lambda section:{})
    assert not c.enabled('enable_database') and not c.gemini_ready()
    with pytest.raises(RuntimeError): c.db()
