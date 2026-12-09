from pathlib import Path
import sys,csv,json,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
P=Path(__file__).resolve().parent
Q=P/'Research_Archive/BC-PMTTP-stage12';sys.path.insert(0,str(Q))
import run as s
FAMILIES=['euclidean','outlier','clustered','linear']; refs={}
for r in csv.DictReader(open(Q/'representatives.csv')):refs.setdefault(int(r['class']),[]).append(int(r['mask']))
BUDGETS=(0,4,6,8); PAIRS={};STRUCT=[]
for c,F in refs.items():
 ns=s.neighbors(F,8); rr=[];counts={d:[0,0,0] for d in range(9)}
 for G in ns:
  d=sum(4-(a&b).bit_count() for a,b in zip(F,G)); counts[d][0]+=1
  if F[-1]&G[0]:continue
  counts[d][1]+=1; rows=tuple(s.row(m) for m in tuple(F)+G);A=s.opponents(rows,8)
  z,sol=s.orient(A,np.zeros((8,8),dtype=np.int64))
  if z>=10**9:continue
  counts[d][2]+=1;rr.append((d,rows,A))
 PAIRS[c]=rr
 for B in BUDGETS:
  a,b,k=np.sum([counts[d] for d in range(B+1)],axis=0);STRUCT.append(dict(cls=c,budget=B,structural=int(a),boundary=int(b),operational=int(k),ratio=float(k/a)))
def generate(family,seed):
 r=np.random.default_rng(seed+1000*FAMILIES.index(family))
 if family=='euclidean':p=r.uniform(0,1000,(8,2))
 elif family=='outlier':p=np.vstack([r.uniform(0,150,(7,2)),[1200,1200]])
 elif family=='clustered':p=np.vstack([r.uniform(0,150,(4,2)),r.uniform(0,150,(4,2))+900])
 else:p=np.column_stack([r.uniform(0,1000,8),np.zeros(8)])
 D=np.ceil(np.linalg.norm(p[:,None,:]-p[None,:,:],axis=2)).astype(np.int64)
 assert np.all(D[:,:,None]<=D[:,None,:]+D[None,:,:]);return dict(id=f'{family}_8_{seed}',family=family,n=8,seed=seed,coordinates=p.tolist(),distance=D.tolist())
def evaluate(item):
 D=np.array(item['distance'],np.int64); out=[]
 for c,pairs in PAIRS.items():
  best={};t0=time.perf_counter()
  for d,rows,A in pairs:
   cost,sol=s.orient(A,D);assert cost<10**9
   if d not in best or cost<best[d][0]:
    schedule=[[(i,j) if ((sol[i]>>j)&1)^(t>=7) else (j,i) for i,j in r] for t,r in enumerate(rows)]
    assert s.validate(schedule,8) and s.metrics(schedule,D)[:2]==(cost,d)
    best[d]=(int(cost),schedule)
  for B in BUDGETS:
   cost,d=min((v[0],d) for d,v in best.items() if d<=B)
   out.append(dict(cls=c,id=item['id'],budget=B,cost=cost,deviation=d,schedule=best[d][1],seconds_all_budgets=time.perf_counter()-t0))
 return out
if __name__=='__main__':
 items=[generate(f,seed) for f in FAMILIES for seed in range(105,120)]
 (P/'new_instances.json').write_text(json.dumps(items));
 with open(P/'operational.csv','w') as f:w=csv.DictWriter(f,fieldnames=STRUCT[0]);w.writeheader();w.writerows(STRUCT)
 print('operational',STRUCT,flush=True)
 out=[]
 with ProcessPoolExecutor(max_workers=3) as ex:
  for i,records in enumerate(ex.map(evaluate,items)):
   out.extend(records);(P/'new_witnesses.json').write_text(json.dumps(out));print('completed',i+1,items[i]['id'],flush=True)
 with open(P/'new_runs.csv','w') as f:
  keys=[k for k in out[0] if k!='schedule'];w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(out)
