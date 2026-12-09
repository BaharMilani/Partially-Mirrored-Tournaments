"""Matched fixed-reference comparison: first added seed (105) in each family, cyclic choice of reference, budgets 0,4. SABC repeated 5x; MILP 1x with 15s solver cap, not a replicated speed test."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,csv,json,time,statistics
import numpy as np
P=Path(__file__).resolve().parent; Q=P/'Research_Archive/BC-PMTTP-stage8'; R=P/'Research_Archive/BC-PMTTP-stage12'
sys.path.insert(0,str(R));import run as s
src=(Q/'independent_milp.py').read_text().split("if __name__")[0];src=src.replace('def solve(D,B,seconds=10):','def solve(D,B,seconds=10,ref=None):');a=src.index(' # Uniform instances');b=src.index(' A=coo_matrix',a);src=src[:a]+''' if ref is not None:
  for t,row in enumerate(ref):
   for i,j in row: con(p(i,j,t),1,1)
'''+src[b:];ns={'__file__':str(Q/'independent_milp.py')};exec(src,ns);solve=ns['solve']
refs={}
for r in csv.DictReader(open(R/'representatives.csv')):refs.setdefault(int(r['class']),[]).append(int(r['mask']))
items={x['id']:x for x in json.load(open(P/'new_instances.json'))}; truth={(x['id'],int(x['cls']),int(x['budget'])):int(x['cost']) for x in csv.DictReader(open(P/'new_runs.csv'))}
# Prespecified fixed list, no selection on objective, first extra seed in all four families.
plan=[('euclidean_8_105',1),('outlier_8_105',2),('clustered_8_105',4),('linear_8_105',6)]
F=refs[1];r=tuple(s.row(m) for m in F);s.orient(s.opponents(r+r,8),np.zeros((8,8),np.int64))
out=[]
for name,c in plan:
 D=np.array(items[name]['distance'],np.int64);F=refs[c];ref=tuple(s.row(m) for m in F)
 for B in [0,4]:
  times=[];best=None;count=None;valid=None
  for rep in range(5):
   t=time.perf_counter();neighbors=s.neighbors(F,B);v=0;z=10**12
   for G in neighbors:
    if F[-1]&G[0]:continue
    rows=ref+tuple(s.row(m) for m in G);cost,sol=s.orient(s.opponents(rows,8),D)
    if cost>=10**9:continue
    v+=1
    if cost<z:
     schedule=[[(i,j) if ((sol[i]>>j)&1)^(k>=7) else (j,i) for i,j in row] for k,row in enumerate(rows)]
     assert s.validate(schedule,8) and s.metrics(schedule,D)[0]==cost;z=int(cost)
   times.append(time.perf_counter()-t);assert z==truth[name,c,B];best=z;count=len(neighbors);valid=v
  t=time.perf_counter();m=solve(D,B,15,ref);elapsed=time.perf_counter()-t
  if m['status']==0:assert m['cost']==best
  if m['cost'] is not None:assert m['cost']>=best
  if m['lower_bound'] is not None:assert m['lower_bound']<=best+1e-4
  rec=dict(instance=name,cls=c,B=B,sabc_cost=best,structural=count,feasible=valid,sabc_median_sec=statistics.median(times),sabc_min_sec=min(times),sabc_max_sec=max(times),sabc_times=times,milp_status=m['status'],milp_cost=m['cost'],milp_bound=m['lower_bound'],milp_seconds=elapsed,milp_solver_seconds=m['seconds'],milp_schedule=m['schedule'],milp_message=m['message'])
  out.append(rec);(P/'milp_extension.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in rec.items() if k not in ('milp_schedule','sabc_times')},flush=True)
  keys=[k for k in rec if k not in ('milp_schedule','sabc_times','milp_message')]
  with open(P/'milp_extension.csv','w') as f:w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(out)
