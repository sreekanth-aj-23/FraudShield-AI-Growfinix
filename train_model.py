import argparse
from pathlib import Path
import joblib, pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, accuracy_score, precision_recall_curve
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
ROOT=Path(__file__).resolve().parent
FEATURES=['Time']+[f'V{i}' for i in range(1,29)]+['Amount']
def train(path):
    df=pd.read_csv(path).drop_duplicates()
    df=df[FEATURES+['Class']].apply(pd.to_numeric,errors='raise').dropna()
    if not np.isfinite(df.to_numpy()).all() or set(df.Class.unique())!={0,1}: raise ValueError('Expected finite numeric features and binary Class labels.')
    X=df[FEATURES]; y=df.Class.astype(int)
    Xdev,Xtest,ydev,ytest=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    Xtr,Xval,ytr,yval=train_test_split(Xdev,ydev,test_size=.25,stratify=ydev,random_state=42)
    k=min(5,int(ytr.value_counts().min())-1)
    if k<1: raise ValueError('Not enough minority samples.')
    models={'Isolation Forest':Pipeline([('scale',StandardScaler()),('model',IsolationForest(n_estimators=100,random_state=42,n_jobs=-1))]),'Logistic Regression':Pipeline([('scale',StandardScaler()),('smote',SMOTE(random_state=42,k_neighbors=k)),('model',LogisticRegression(max_iter=1000))]),'Random Forest':Pipeline([('scale',StandardScaler()),('smote',SMOTE(random_state=42,k_neighbors=k)),('model',RandomForestClassifier(n_estimators=80,max_depth=14,n_jobs=-1,random_state=42))])}
    metrics=[]; thresholds={}; matrices={}; curves={}
    for name,m in models.items():
        if name=='Isolation Forest': m.fit(Xtr[ytr==0]); score=lambda x:-m.decision_function(x)
        else: m.fit(Xtr,ytr); score=lambda x:m.predict_proba(x)[:,1]
        p,r,t=precision_recall_curve(yval,score(Xval)); f=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12); threshold=float(t[np.argmax(f)]); thresholds[name]=threshold
        s=score(Xtest); pred=(s>=threshold).astype(int)
        metrics.append({'Model':name,'Accuracy':accuracy_score(ytest,pred),'Precision':precision_score(ytest,pred,zero_division=0),'Recall':recall_score(ytest,pred,zero_division=0),'F1':f1_score(ytest,pred),'ROC-AUC':roc_auc_score(ytest,s),'PR-AUC (AP)':average_precision_score(ytest,s)})
        matrices[name]=confusion_matrix(ytest,pred,labels=[0,1]); pp,rr,_=precision_recall_curve(ytest,s); curves[name]=(rr,pp)
    (ROOT/'models').mkdir(exist_ok=True)
    joblib.dump(dict(models=models,thresholds=thresholds,metrics=metrics,matrices=matrices,curves=curves,counts=y.value_counts().to_dict(),train_counts=ytr.value_counts().to_dict(),source=Path(path).name,samples=df.groupby('Class').head(5)),ROOT/'models/bundle.joblib')
    print(pd.DataFrame(metrics).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',default=str(ROOT/'data/demo.csv')); train(p.parse_args().data)
