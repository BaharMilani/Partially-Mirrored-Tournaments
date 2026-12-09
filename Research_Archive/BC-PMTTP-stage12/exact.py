"""Exhaustive opponent schedules, branch-and-bound over home assignments.
Integer nonnegative distances; no heuristic pruning. For n=4,6 only.
"""
import numpy as np
from numba import njit
from core import schedules,opponents,validate,metrics

@njit(cache=False)
def dfs(i,n,vals,order,mins,chosen,total,best,sol):
    if total+mins[i]>=best[0]: return
    if i==n:
        best[0]=total
        for j in range(n): sol[j]=chosen[j]
        return
    for k in range(order.shape[1]):
        mask=order[i,k]; c=vals[i,mask]
        if c>=1000000000: break
        if total+c+mins[i+1]>=best[0]: break
        good=True
        for j in range(i):
            if ((mask>>j)&1)==((chosen[j]>>i)&1): good=False; break
        if good:
            chosen[i]=mask
            dfs(i+1,n,vals,order,mins,chosen,total+c,best,sol)

@njit(cache=False)
def solve(A,D,L):
    P,n,R=A.shape; M=n*R//2; K=1<<n
    bests=np.full(M+1,1000000000,np.int64); witnesses=np.full((M+1,n+2),-1,np.int64)
    # precompute valid home pattern and cost for each opponent sequence pair on demand
    vals=np.empty((n,K),np.int64); order=np.empty((n,K),np.int64); mins=np.empty(n+1,np.int64); chosen=np.empty(n,np.int64); sol=np.empty(n,np.int64); best=np.empty(1,np.int64)
    # only masks with own bit zero; first half home for bit=1, second half reversed
    masks=np.empty((n,K//2),np.int64)
    for i in range(n):
        k=0
        for m in range(K):
            if not ((m>>i)&1): masks[i,k]=m; k+=1
    # cached per-team cost by opponent permutation pair and orientation mask
    # opponent sequences represented by base-n code, map to compact index
    codes=np.zeros((P,n),np.int64); mapping=np.full((n,n**R),-1,np.int64); sequences=np.empty((n,120,R),np.int64); counts=np.zeros(n,np.int64)
    for a in range(P):
        for i in range(n):
            code=0
            for t in range(R): code=code*n+A[a,i,t]
            idx=mapping[i,code]
            if idx<0:
                idx=counts[i]; counts[i]+=1; mapping[i,code]=idx; sequences[i,idx]=A[a,i]
            codes[a,i]=idx
    cache=np.full((n,120,120,K),1000000000,np.int64)
    for i in range(n):
        for a in range(counts[i]):
            for b in range(counts[i]):
                for mask in masks[i]:
                    prev=i; cost=0; run=0; last=-1; valid=True
                    for t in range(2*R):
                        j=sequences[i,a,t] if t<R else sequences[i,b,t-R]
                        h=(mask>>j)&1
                        if t>=R: h=1-h
                        run=run+1 if h==last else 1; last=h
                        if run>L: valid=False; break
                        loc=i if h else j; cost+=D[prev,loc]; prev=loc
                    if valid: cache[i,a,b,mask]=cost+D[prev,i]
    pairs=0; pruned=0
    for a in range(P):
        for b in range(P):
            dev=0; valid=True
            for i in range(n):
                if A[a,i,R-1]==A[b,i,0]: valid=False; break
                for t in range(R): dev+=A[a,i,t]!=A[b,i,t]
            if not valid: continue
            dev//=2; pairs+=1
            mins[n]=0
            for i in range(n-1,-1,-1):
                vals[i]=cache[i,codes[a,i],codes[b,i]]
                # sort only if lower bound promising, later
                mins[i]=mins[i+1]+np.min(vals[i])
            if mins[0]>=bests[dev]: pruned+=1; continue
            for i in range(n): order[i]=np.argsort(vals[i])
            best[0]=bests[dev]
            dfs(0,n,vals,order,mins,chosen,0,best,sol)
            if best[0]<bests[dev]:
                bests[dev]=best[0]; witnesses[dev,0]=a; witnesses[dev,1]=b; witnesses[dev,2:]=sol
    return bests,witnesses,pairs,pruned

def run(D,L=3):
    n=len(D); assert n in (4,6); D=np.asarray(D,dtype=np.int64)
    assert D.shape==(n,n) and np.all(D>=0) and np.max(D)*n*(2*n-1)<1000000000
    rows=schedules(n); A=np.array([opponents(r,n) for r in rows]); best,wit,pairs,pruned=solve(A,D,L)
    out=[]
    for m,c in enumerate(best):
        if c>=1000000000: continue
        a,b,*masks=wit[m]; schedule=[]
        for phase,idx in enumerate([a,b]):
            for row in rows[idx]:
                schedule.append([(i,j) if ((masks[i]>>j)&1)^phase else (j,i) for i,j in row])
        validate(schedule,n,L); assert metrics(schedule,D)[:2]==(c,m)
        out.append(dict(deviation=m,cost=int(c),schedule=schedule))
    return out,dict(schedules=len(rows),pairs=int(pairs),pruned=int(pruned))
