"""Independent directed-fixture MILP, SciPy/HiGHS; no earlier exact solver used."""
import sys,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix
ROOT=Path(__file__).resolve().parent; sys.path.insert(0,str(ROOT/'src'))
from core import validate,metrics

def solve(D,B,seconds=10):
 n=len(D); R=n-1; T=2*R; E=[(i,j) for i in range(n) for j in range(i+1,n)]; M=len(E)
 obj=[]; integ=[]; lo=[]; hi=[]; rr=[]; cc=[]; vv=[]; lb=[]; ub=[]
 def var(cost=0,integer=0):
  v=len(obj);obj.append(cost);integ.append(integer);lo.append(0);hi.append(1);return v
 def con(terms,l=-np.inf,u=np.inf):
  row=len(lb);lb.append(l);ub.append(u)
  for v,c in terms: rr.append(row);cc.append(v);vv.append(c)
 x={(i,j,t):var(integer=1) for i in range(n) for j in range(n) if i!=j for t in range(T)}
 def p(i,j,t): return [(x[i,j,t],1),(x[j,i,t],1)]
 def q(i,k,t): return [(x[i,j,t],1) for j in range(n) if j!=i] if k==i else [(x[k,i,t],1)]
 def neg(a): return [(v,-c) for v,c in a]
 for i in range(n):
  for t in range(T): con([v for j in range(n) if j!=i for v in p(i,j,t)],1,1)
  for j in range(n):
   if i!=j: con([(x[i,j,t],1) for t in range(T)],1,1)
  for t in range(T-3): con([a for s in range(t,t+4) for a in q(i,i,s)],1,3)
 for i,j in E:
  for h in range(2): con([v for t in range(h*R,(h+1)*R) for v in p(i,j,t)],1,1)
  con(p(i,j,R-1)+p(i,j,R),u=1)
 if B==0:
  for i,j in E:
   for t in range(R): con(p(i,j,t)+neg(p(i,j,t+R)),0,0)
 elif B<M:
  z=[]
  for i,j in E:
   for t in range(R):
    a=var();z.append((a,1));con([(a,1)]+neg(p(i,j,t)),u=0);con([(a,1)]+neg(p(i,j,t+R)),u=0);con([(a,-1)]+p(i,j,t)+p(i,j,t+R),u=1)
  con(z,l=M-B)
 # Flow marginals force the location transition at integral fixture assignments.
 for i in range(n):
  for k in range(n):
   for v,c in q(i,k,0): obj[v]+=int(D[i,k])*c
   for v,c in q(i,k,T-1): obj[v]+=int(D[k,i])*c
  for t in range(T-1):
   y={(k,l):var(int(D[k,l])) for k in range(n) for l in range(n)}
   for k in range(n): con([(y[k,l],1) for l in range(n)]+neg(q(i,k,t)),0,0)
   for l in range(n): con([(y[k,l],1) for k in range(n)]+neg(q(i,l,t+1)),0,0)
 # Uniform instances invariant under every team relabeling: fix first directed matching.
 if np.all(D[~np.eye(n,dtype=bool)]==D[0,1]):
  for i in range(0,n,2): lo[x[i,i+1,0]]=1
 A=coo_matrix((vv,(rr,cc)),shape=(len(lb),len(obj))).tocsc()
 t=time.perf_counter(); res=milp(np.array(obj,float),integrality=np.array(integ),bounds=Bounds(lo,hi),constraints=LinearConstraint(A,lb,ub),options={'time_limit':seconds,'mip_rel_gap':0.0}); elapsed=time.perf_counter()-t
 out={'budget':B,'status':int(res.status),'message':res.message,'seconds':elapsed,'cost':None,'lower_bound':getattr(res,'mip_dual_bound',None),'gap':getattr(res,'mip_gap',None),'schedule':None,'vars':len(obj),'constraints':len(lb)}
 if res.x is not None:
  rows=[[] for t in range(T)]
  for (i,j,t),v in x.items():
   if res.x[v]>.5: rows[t].append([i,j])
  assert validate(rows,n); c,m,_=metrics(rows,D);assert m<=B and abs(c-res.fun)<1e-3
  out.update(cost=c,deviation=m,schedule=rows)
 return out
if __name__=='__main__':
 items={i['id']:i for i in json.loads((ROOT/'data/instances.json').read_text())}
 results=[]
 for name,B,secs in [('uniform_4_0',0,8),('NL4',6,10),('uniform_6_0',0,10),('uniform_6_0',15,10),('NL6',15,10)]:
  D=np.array(items[name]['distance']); out=solve(D,B,secs);out['id']=name;results.append(out);print({k:v for k,v in out.items() if k!='schedule'},flush=True);(ROOT/'milp_results.json').write_text(json.dumps(results,indent=2))
