from itertools import combinations
import numpy as np

def matchings(vertices):
    if not vertices:
        yield (); return
    a,*rest=vertices
    for b in rest:
        for m in matchings([v for v in rest if v!=b]):
            yield ((a,b),)+m

def schedules(n):
    ms=list(matchings(list(range(n))))
    def walk(used,rows):
        if len(rows)==n-1:
            yield tuple(rows); return
        for m in ms:
            if not used.intersection(m):
                yield from walk(used.union(m),rows+[m])
    return list(walk(set(),[]))

def opponents(rows,n):
    a=np.empty((n,len(rows)),dtype=np.int64)
    for t,row in enumerate(rows):
        for i,j in row: a[i,t]=j; a[j,t]=i
    return a

def validate(rows,n,L=3):
    assert len(rows)==2*(n-1)
    seen=set(); halves=[set(),set()]; opp=[[] for _ in range(n)]; home=[[] for _ in range(n)]
    for t,row in enumerate(rows):
        assert sorted(v for m in row for v in m)==list(range(n))
        for i,j in row:
            assert (i,j) not in seen; seen.add((i,j))
            edge=tuple(sorted((i,j))); h=t//(n-1)
            assert edge not in halves[h]; halves[h].add(edge)
            opp[i].append(j); opp[j].append(i); home[i].append(1); home[j].append(0)
    for i in range(n):
        assert all(a!=b for a,b in zip(opp[i],opp[i][1:]))
        assert all(0<sum(home[i][t:t+L+1])<L+1 for t in range(len(rows)-L))
    return True

def metrics(rows,D):
    n=len(D); R=n-1; loc=[[i] for i in range(n)]; rnd={}
    for t,row in enumerate(rows):
        for i,j in row:
            loc[i].append(i); loc[j].append(i)
            rnd.setdefault(tuple(sorted((i,j))),[]).append(t%R)
    costs=[sum(D[a,b] for a,b in zip(p+[i],(p+[i])[1:])) for i,p in enumerate(loc)]
    return int(sum(costs)),int(sum(a!=b for a,b in rnd.values())),list(map(int,costs))
