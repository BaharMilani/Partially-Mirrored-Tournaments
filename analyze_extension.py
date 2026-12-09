"""Matrix-level holdout and pooled summaries; independent validation and exact small-n moments."""
from pathlib import Path
import json,csv,sys
from fractions import Fraction
import numpy as np,pandas as pd
from scipy.stats import spearmanr
P=Path(__file__).resolve().parent; Q=P/'Research_Archive/BC-PMTTP-stage12';A=P/'Research_Archive/BC-PMTTP-stage22'
sys.path.insert(0,str(A));from audit22 import verify
old=pd.read_csv(Q/'runs.csv');new=pd.read_csv(P/'new_runs.csv');items=json.load(open(Q/'instances.json'))+json.load(open(P/'new_instances.json'));D={i['id']:i['distance'] for i in items};fam={i['id']:i['family'] for i in items}
refs={}
for r in csv.DictReader(open(Q/'representatives.csv')):refs.setdefault(int(r['class']),[]).append(int(r['mask']))
from itertools import combinations
edges=list(combinations(range(8),2));rows={c:[set(e for k,e in enumerate(edges) if m>>k&1) for m in ref] for c,ref in refs.items()}
ws=json.load(open(P/'new_witnesses.json'));assert len(ws)==1440
for w in ws:
 c,m=verify(w['schedule'],D[w['id']]);assert (c,m)==(w['cost'],w['deviation']) and m<=w['budget']; assert [set(tuple(sorted(e)) for e in r) for r in w['schedule'][:7]]==rows[w['cls']]
assert len(set(tuple(map(tuple,i['distance'])) for i in items))==80
# exact check against original structural arrays at B=8, not duplicated per budget.
ops=pd.read_csv(P/'operational.csv');base=old[old.budget==8].groupby('cls')[['structural','no_repeat','orientation_feasible']].first();assert np.array_equal(ops[ops.budget==8][['structural','boundary','operational']].to_numpy(),base.to_numpy())
allr=pd.concat([old[['id','cls','budget','cost','deviation']],new[['id','cls','budget','cost','deviation']]],ignore_index=True)
assert not allr.duplicated(['id','cls','budget']).any(); z=allr.pivot(index=['id','cls'],columns='budget',values='cost').reset_index();assert ((z[0]>=z[4])&(z[4]>=z[6])&(z[6]>=z[8])).all()
z['family']=z.id.map(fam);z['cohort']=np.where(z.id.isin(new.id),'validation','original');z['absolute']=z[0]-z[8];z['relative']=100*z.absolute/z[0];z.to_csv(P/'combined_costs.csv',index=False)
for k in [4,6,8]:z[f's{k}']=100*(z[0]-z[k])/z[0]
rng=np.random.default_rng(20261209)
def ci(a):
 a=np.array(a);return list(np.quantile(a[rng.integers(0,len(a),(10000,len(a)))].mean(1),[.025,.975]))
summary=[];cohort_rows=[];features=[];geo=[]
feature=pd.read_csv(P/'previous_supplement/revision_final/structural_features.csv') if (P/'previous_supplement/revision_final/structural_features.csv').exists() else None
for cohort in ['original','validation','pooled']:
 sub=z if cohort=='pooled' else z[z.cohort==cohort]; matrix=sub.groupby(['id','family'])[['relative','absolute','s4','s6','s8']].mean().reset_index(); boot=[]
 for f,g in matrix.groupby('family'):
  rr=g.relative.to_numpy();boot.append(rr[rng.integers(0,len(rr),(10000,len(rr)))].mean(1));lo,hi=ci(rr)
  summary.append(dict(cohort=cohort,family=f,n=len(g),mean4=g.s4.mean(),mean6=g.s6.mean(),mean8=g.relative.mean(),ci_low=lo,ci_high=hi,mean_absolute=g.absolute.mean()))
 a=np.stack(boot).mean(0);best=sub.groupby('id')[[0,8]].min();best_s=100*(best[0]-best[8])/best[0];cohort_rows.append(dict(cohort=cohort,matrices=len(matrix),cases=len(sub),improved=int((sub.absolute>0).sum()),mean=float(matrix.relative.mean()),ci_low=float(np.quantile(a,.025)),ci_high=float(np.quantile(a,.975)),best_mean=float(best_s.mean()),best_improved=int((best_s>0).sum())))
 # within-matrix associations with baseline and structural features
 for id,g in sub.groupby('id'):
  g=g.sort_values('cls');ff=ops[ops.budget==8].sort_values('cls'); cols={'baseline':g[0].to_numpy(),'structural':ff.structural.to_numpy(),'operational':ff.operational.to_numpy(),'eta':ff.ratio.to_numpy()}
  for name,v in cols.items():
   for metric in ['relative','absolute']:
    a=g[metric].to_numpy();rho=float(spearmanr(v,a).statistic) if len(set(a))>1 and len(set(v))>1 else np.nan
    features.append(dict(cohort=cohort,id=id,feature=name,response=metric,rho=rho))
  d=np.array(D[id]);v=d[np.triu_indices(8,1)];geo.append(dict(cohort=cohort,id=id,family=fam[id],mean_distance=v.mean(),sd_distance=v.std(),cv=v.std()/v.mean(),relative=g.relative.mean(),absolute=g.absolute.mean()))
summary=pd.DataFrame(summary);summary.to_csv(P/'family_ci.csv',index=False);pd.DataFrame(cohort_rows).to_csv(P/'cohort_summary.csv',index=False);pd.DataFrame(features).to_csv(P/'within_matrix_correlations.csv',index=False);ge=pd.DataFrame(geo);ge.to_csv(P/'geography.csv',index=False)
cs=pd.DataFrame(features).groupby(['cohort','feature','response']).rho.agg(['mean','count']).reset_index();cs.to_csv(P/'correlation_summary.csv',index=False)
gc=[]
for co,g in ge.groupby('cohort'):
 for x in ['mean_distance','sd_distance','cv']:
  for y in ['relative','absolute']:
   gc.append(dict(cohort=co,feature=x,response=y,rho=spearmanr(g[x],g[y]).statistic,n=len(g)))
pd.DataFrame(gc).to_csv(P/'geography_correlations.csv',index=False)
# Independent exact moments on K4 and K6; K8 archival frequency check.
sys.path.insert(0,str(Q));from core import schedules
mom=[]
for n in [4,6]:
 sc=schedules(n);F=sc[0];fe={e:t for t,r in enumerate(F) for e in r};ms=[sum(fe[e]!=t for t,r in enumerate(G) for e in r) for G in sc];mean=Fraction(sum(ms),len(ms));var=Fraction(sum((Fraction(x)-mean)**2 for x in ms),len(ms));assert mean==Fraction(n*(n-2),2) and var==Fraction(n*(n-2),2*(n-3));mom.append(dict(n=n,count=len(sc),mean=str(mean),variance=str(var)))
sp=pd.read_csv(Q/'spectra.csv')
for c,g in sp.groupby('class'):
 total=int(g['count'].sum());mean=Fraction(int((g.deviation*g['count']).sum()),total);var=sum(Fraction(int(k),total)*(Fraction(int(d))-mean)**2 for d,k in zip(g.deviation,g['count']));assert mean==24 and var==Fraction(24,5);mom.append(dict(n=8,cls=int(c),count=total,mean=str(mean),variance=str(var)))
(P/'moment_check.json').write_text(json.dumps(mom,indent=2));(P/'validation.json').write_text(json.dumps(dict(new_verified=len(ws),distinct_matrices=len(items),operational_B8_matches_archive=True,monotonic=True),indent=2))
print(summary.to_string(index=False));print(pd.DataFrame(cohort_rows).to_string(index=False));print(cs.to_string(index=False));print(pd.DataFrame(gc).to_string(index=False));print(mom)
