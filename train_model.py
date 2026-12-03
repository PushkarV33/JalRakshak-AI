"""Optional retraining; existing models are not changed unless this script is run."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
ROOT=Path(__file__).resolve().parent
FEATURES=['leakage_signals','daily_usage_liters','pressure_bar','pipe_age_years','repair_delay_days','night_flow_liters']
TARGET='high_water_waste_risk'
def main():
    candidates=[ROOT/'data'/'demo_water_risk_dataset.csv',ROOT/'demo_water_risk_dataset.csv',ROOT/'JalRakshak-AI'/'data'/'demo_water_risk_dataset.csv',ROOT/'JalRakshak-AI'/'demo_water_risk_dataset.csv']
    path=next((p for p in candidates if p.is_file()),None)
    if path is None: raise FileNotFoundError('Place your existing dataset in data/demo_water_risk_dataset.csv')
    df=pd.read_csv(path)[FEATURES+[TARGET]].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).dropna().drop_duplicates()
    df=df[(df[FEATURES]>=0).all(axis=1)&df.leakage_signals.between(0,10)&(df.night_flow_liters<=df.daily_usage_liters)&df[TARGET].isin([0,1])]
    if len(df)<20 or len(df[TARGET].value_counts())!=2 or df[TARGET].value_counts().min()<5: raise ValueError('Not enough valid samples in both classes.')
    Xtr,Xte,ytr,yte=train_test_split(df[FEATURES],df[TARGET].astype(int),test_size=.2,random_state=42,stratify=df[TARGET])
    normal=Xtr[ytr==0]
    if len(normal)<10: raise ValueError('At least 10 lower-risk training observations required for Isolation Forest.')
    m=RandomForestClassifier(n_estimators=200,max_depth=10,min_samples_split=4,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=-1).fit(Xtr,ytr)
    a=IsolationForest(n_estimators=200,contamination=.05,random_state=42,n_jobs=-1).fit(normal)
    pred=m.predict(Xte); auc=roc_auc_score(yte,m.predict_proba(Xte)[:,list(m.classes_).index(1)])
    text=f'Synthetic holdout only\nAccuracy: {accuracy_score(yte,pred):.4f}\nROC AUC: {auc:.4f}\n'+classification_report(yte,pred,zero_division=0)
    out=ROOT/'models'; out.mkdir(exist_ok=True); joblib.dump(m,out/'water_risk_model.joblib'); joblib.dump(a,out/'anomaly_model.joblib'); pd.DataFrame({'Feature':FEATURES,'Importance':m.feature_importances_}).to_csv(out/'feature_importance.csv',index=False); (ROOT/'model_evaluation.txt').write_text(text,encoding='utf-8'); print(text)
if __name__=='__main__': main()
