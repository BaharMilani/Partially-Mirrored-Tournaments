import json,csv
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr, wilcoxon, binomtest
from core import validate,metrics
from run import row
P=Path(__file__).parent
x=pd.read_csv(P/'runs.csv'); ws=json.load(open(P/'witnesses.json')); items={a['id']:a for a in json.load(open(P/'instances.json'))};refs={}
for a in csv.DictReader(open(P/'representatives.csv')):refs.setdefault(int(a['class']),[]).append(int(a['mask']))
assert len(x)==len(ws)==480 and not x.duplicated(['id','cls','budget']).any()
for w in ws:
 s=w['schedule'];assert validate(s,8);assert metrics(s,np.array(items[w['id']]['distance']))[:2]==(w['cost'],w['deviation']);assert w['deviation']<=w['budget'];assert all(set(map(tuple,map(sorted,s[t])))==set(row(m)) for t,m in enumerate(refs[w['cls']]))
p=x.pivot(index=['id','cls'],columns='budget',values='cost');assert (np.diff(p.values,axis=1)<=0).all();g=p.rsub(p[0],axis=0).div(p[0],axis=0)*100;g=g.reset_index();g['family']=g.id.map(lambda i:items[i]['family']);g.to_csv(P/'savings.csv',index=False)
# Matrix-level paired observations, stratified bootstrap, exploratory only.
rng=np.random.default_rng(20261207); per=g.groupby(['family','id'])[[0,4,6,8]].mean(); samples=[]
for _ in range(10000):samples.append(np.concatenate([v.values[rng.integers(0,len(v),len(v))] for _,v in per.groupby(level=0)]).mean(axis=0))
ci=np.quantile(samples,[.025,.975],axis=0); print('budget mean',per.mean().to_dict(),'CI',ci.tolist());print('family',g.groupby('family')[[4,6,8]].mean());print('class',g.groupby('cls')[[4,6,8]].mean()); print('improved', (g[[4,6,8]]>0).sum()); print('max',g[8].max());
a=g.pivot(index='id',columns='cls',values=8);d=a[1]-a[6];print('xor-circular',d.mean(),(d>0).sum(),(d==0).sum(),(d<0).sum(),wilcoxon(d));print('rank corr per matrix',np.mean([spearmanr([42,26,18,14,6,0],v).statistic for v in a.values]));print('best cost',p.groupby('id').min().pipe(lambda z:100*(z[0]-z[8])/z[0]).describe());print('best improves', (p.groupby('id').min()[0]>p.groupby('id').min()[8]).sum())
summary={'verified':len(ws),'budget_mean':per.mean().to_dict(),'budget_ci':ci.tolist(),'family':g.groupby('family')[[4,6,8]].mean().to_dict(orient='index'),'class':g.groupby('cls')[[4,6,8]].mean().to_dict(orient='index'),'xor_minus_circular_mean':d.mean(),'wilcoxon_p_exploratory':wilcoxon(d).pvalue,'improved':(g[[4,6,8]]>0).sum().to_dict()};(P/'summary.json').write_text(json.dumps(summary,indent=2));print('verified',len(ws))
