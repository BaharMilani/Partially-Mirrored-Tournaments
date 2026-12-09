import csv,json,itertools,time
from pathlib import Path
import numpy as np
from numba import njit
from core import matchings,opponents,validate,metrics
from exact import dfs
P=Path(__file__).resolve().parent
edges=list(itertools.combinations(range(8),2)); index={e:i for i,e in enumerate(edges)}
def mask(row):return sum(1<<index[e] for e in row)
def row(m):return tuple(e for k,e in enumerate(edges) if m>>k&1)
ms=[mask(r) for r in matchings(list(range(8)))]
def neighbors(ref,B):
    opts=[[(m,4-(m&f).bit_count()) for m in ms] for f in ref]
    def rec(r,used,d,seq):
        if r==7:yield tuple(seq);return
        for m,k in opts[r]:
            if d+k<=B and not used&m:yield from rec(r+1,used|m,d+k,seq+[m])
    return list(rec(0,0,0,[]))
@njit(cache=False)
def orient_dfs(i, n, vals, opts, cm, req, chosen, total, best, sol):
    if i==n:
        if total<best[0]:
            best[0]=total
            sol[:]=chosen
        return
    lb=total
    for j in range(i,n):
        lb+=cm[j,i,req[j]]
    if lb>=best[0]:return
    p=req[i]
    for k in range(1<<(n-i-1)):
        m=opts[i,p,k];cost=vals[i,m]
        if cost>=1000000000:break
        chosen[i]=m
        for j in range(i+1,n):
            req[j]|=((1-((m>>j)&1))<<i)
        orient_dfs(i+1,n,vals,opts,cm,req,chosen,total+cost,best,sol)
        for j in range(i+1,n):req[j]&=~(1<<i)

@njit(cache=False)
def orient(A,D):
    n=8;R=7;K=256;inf=1000000000
    vals=np.full((n,K),inf,np.int64)
    cm=np.full((n,n,K),inf,np.int64)
    opts=np.zeros((n,K,128),np.int64)
    for i in range(n):
        for m in range(K):
            if (m>>i)&1:continue
            prev=i;cost=0;last=-1;run=0;ok=True
            for t in range(14):
                j=A[i,t];h=((m>>j)&1)^(t>=R);run=run+1 if h==last else 1;last=h
                if run>3:ok=False;break
                loc=i if h else j;cost+=D[prev,loc];prev=loc
            if not ok:continue
            cost+=D[prev,i];vals[i,m]=cost
            for d in range(i+1):
                p=m&((1<<d)-1)
                if cost<cm[i,d,p]:cm[i,d,p]=cost
        for p in range(1<<i):
            kmax=1<<(n-i-1)
            ms=np.empty(kmax,np.int64);cs=np.empty(kmax,np.int64)
            for k in range(kmax):
                ms[k]=p|(k<<(i+1));cs[k]=vals[i,ms[k]]
            order=np.argsort(cs)
            for k in range(kmax):opts[i,p,k]=ms[order[k]]
    best=np.array([inf],np.int64);sol=np.full(n,-1,np.int64)
    orient_dfs(0,n,vals,opts,cm,np.zeros(n,np.int64),np.empty(n,np.int64),0,best,sol)
    return best[0],sol

def main():
 refs={};counts={}
 for a in csv.DictReader(open(P/'representatives.csv')):refs.setdefault(int(a['class']),[]).append(int(a['mask']))
 for a in csv.DictReader(open(P/'spectra.csv')):counts.setdefault(int(a['class']),{})[int(a['deviation'])]=int(a['count'])
 items=json.load(open(P/'instances.json'));records=[];witnesses=[];audit=[]
 if (P/'witnesses.json').exists():
    witnesses=json.load(open(P/'witnesses.json'));records=[{k:v for k,v in w.items() if k!='schedule'} for w in witnesses]
 done={(r['cls'],r['id'],r['seed']) for r in records}
 for c,ref in refs.items():
    ns=neighbors(ref,8); assert len(ns)==sum(counts[c][b] for b in range(9))
    histogram={b:0 for b in range(9)}; pairs=[]
    for g in ns:
        d=sum(4-(a&b).bit_count() for a,b in zip(ref,g));histogram[d]+=1
        if ref[-1]&g[0]:continue
        pairs.append((d,[row(m) for m in ref+list(g)]))
    assert all(histogram[b]==counts[c][b] for b in histogram)
    audit.append(dict(cls=c,structural=len(ns),no_repeat=len(pairs),histogram=histogram))
    for item in items:
      for seed in range(1):
        if (c,item['id'],seed) in done:continue
        perm=np.arange(8) if seed==0 else np.random.default_rng(seed).permutation(8)
        D=np.asarray(item['distance'],np.int64);best={}; start=time.perf_counter(); feasible=0
        for d,rs in pairs:
            rr=[tuple(tuple(sorted((int(perm[i]),int(perm[j])))) for i,j in r) for r in rs]
            A=opponents(rr,8);cost,sol=orient(A,D)
            if cost>=1000000000:continue
            feasible+=1
            if d not in best or cost<best[d][0]:
                schedule=[[(i,j) if ((sol[i]>>j)&1)^(t>=7) else (j,i) for i,j in r] for t,r in enumerate(rr)]
                assert validate(schedule,8) and metrics(schedule,D)[:2]==(cost,d)
                best[d]=(int(cost),schedule)
        elapsed=time.perf_counter()-start
        for B in [0,4,6,8]:
            cost,d=min((v[0],d) for d,v in best.items() if d<=B)
            rec=dict(cls=c,id=item['id'],seed=seed,budget=B,cost=cost,deviation=d,structural=len(ns),no_repeat=len(pairs),orientation_feasible=feasible,seconds_all_budgets=elapsed)
            records.append(rec);witnesses.append(dict(rec,schedule=best[d][1]))
        print(c,item['id'],seed,[r['cost'] for r in records[-4:]],flush=True)
        with open(P/'runs.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
        (P/'witnesses.json').write_text(json.dumps(witnesses));(P/'audit.json').write_text(json.dumps(audit,indent=2))
 with open(P/'runs.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
 (P/'witnesses.json').write_text(json.dumps(witnesses));(P/'audit.json').write_text(json.dumps(audit,indent=2))
if __name__=='__main__':main()
