import numpy as np
import pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parent
rng=np.random.default_rng(42)
n=12000
y=np.zeros(n,dtype=int); y[rng.choice(n,120,replace=False)]=1
x=rng.normal(size=(n,28)); x[:,0]+=y*2.5; x[:,3]-=y*3; x[:,10]+=y*2
f=pd.DataFrame(x,columns=[f'V{i}' for i in range(1,29)])
f.insert(0,'Time',np.sort(rng.uniform(0,172800,n))); f['Amount']=rng.lognormal(3.5+y,1,n).round(2); f['Class']=y
(ROOT/'data').mkdir(exist_ok=True)
f.to_csv(ROOT/'data/demo.csv',index=False)
f.sample(500,random_state=42).drop(columns='Class').to_csv(ROOT/'data/sample_transactions.csv',index=False)
print('Synthetic demonstration datasets created.')
