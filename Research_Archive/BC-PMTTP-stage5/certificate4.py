"""Integer-only finite certificate for n=4, phased DRR, L=3, no repeaters.
Uses MET_4=CUT_4 (Deza, Goldengorin, Pasechnik, 2006).
No reliance on previous optimizer, NumPy, or floating-point LP.
"""
from itertools import permutations, product, combinations
from collections import Counter
from pathlib import Path
import json
E=list(combinations(range(4),2))
F=[((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2))]
V=[{},{}]; counts=[0,0]
for a,b in product(permutations(F),repeat=2):
    if a[-1]==b[0]: continue
    for bits in product(range(2),repeat=6):
        home=dict(zip(E,bits)); loc=[[i] for i in range(4)]; h=[[] for _ in range(4)]; schedule=[]
        for t,row in enumerate(a+b):
            games=[]
            for i,j in row:
                if home[i,j]^(t>=3): i,j=j,i
                games.append((i,j));loc[i].append(i);loc[j].append(i);h[i].append(1);h[j].append(0)
            schedule.append(games)
        if any(len(set(s[t:t+4]))==1 for s in h for t in range(3)): continue
        c=Counter(tuple(sorted((u,v))) for i,s in enumerate(loc) for u,v in zip(s,s[1:]+[i]) if u!=v)
        v=tuple(c[e] for e in E); V[1][v]=schedule;counts[1]+=1
        if a==b: V[0][v]=schedule;counts[0]+=1
cuts=[{0},{1},{2},{3},{0,1},{0,2},{0,3}]
def cross(v):return tuple(sum(x for x,(i,j) in zip(v,E) if (i in s)!=(j in s)) for s in cuts)
cert=[]
for v in sorted(V[1]):
    m=next((m for m in sorted(V[0]) if all(x<=y for x,y in zip(cross(m),cross(v)))),None)
    assert m is not None
    cert.append({'phased':v,'mirror':m,'phased_cut_counts':cross(v),'mirror_cut_counts':cross(m),'phased_schedule':V[1][v],'mirror_schedule':V[0][m]})
assert counts==[384,1536] and list(map(len,V))==[126,243]
Path(__file__).with_name('certificate4.json').write_text(json.dumps({'edges':E,'cuts':[sorted(x) for x in cuts],'counts':counts,'certificates':cert},indent=2))
print('PASS: 243/243 vectors have a cut-dominating mirrored witness; 1536 feasible schedules.')
# Independent four-team direct enumeration for all 14 prior instances plus NL4.
prior=Path(__file__).parent.parent/'BC-PMTTP-benchmark/data/synthetic.json'
if prior.exists():
    instances=[x for x in json.loads(prior.read_text()) if x['n']==4]
else: instances=[]
instances.append({'id':'NL4','distance':[[0,745,665,929],[745,0,80,337],[665,80,0,380],[929,337,380,0]]})
for x in instances:
    d=[x['distance'][i][j] for i,j in E]
    vals=[min(sum(a*b for a,b in zip(v,d)) for v in vs) for vs in V]
    assert vals[0]==vals[1]
    print(x['id'],vals)
