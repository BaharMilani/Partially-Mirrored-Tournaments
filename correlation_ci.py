from pathlib import Path
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent
r=pd.read_csv(P/'within_matrix_correlations.csv');g=pd.read_csv(P/'geography.csv')[['cohort','id','family']];r=r.merge(g,on=['cohort','id'],validate='many_to_one');rng=np.random.default_rng(20261210);out=[]
for (co,f,res),v in r.groupby(['cohort','feature','response']):
 a=[];weights=[]
 for fam,w in v.groupby('family'):
  x=w.rho.dropna().to_numpy();assert len(x)==len(w);a.append(x[rng.integers(len(x),size=(10000,len(x)))].mean(axis=1));weights.append(len(x))
 boot=np.average(a,axis=0,weights=weights);lo,hi=np.quantile(boot,[.025,.975]);out.append(dict(cohort=co,feature=f,response=res,n=len(v),mean=v.rho.mean(),low=lo,high=hi))
pd.DataFrame(out).to_csv(P/'correlation_ci.csv',index=False)
print(pd.DataFrame(out).to_string(index=False))
