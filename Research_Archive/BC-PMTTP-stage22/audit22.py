"""Independent archive audit; no imports from earlier optimizers."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations, permutations, product, groupby
from fractions import Fraction as Q
import json,csv
P=Path(__file__).resolve().parent
ROOT=P/'inputs' if (P/'inputs').exists() else P.parent

def load(st,f):return json.loads((ROOT/f'BC-PMTTP-stage{st}'/f).read_text())
def verify(s,D):
 n=len(D);R=n-1; E=set(combinations(range(n),2)); assert len(s)==2*R
 venue=[[i] for i in range(n)];opp=[[] for i in range(n)];flags=[[] for i in range(n)]; rounds=[{},{}]; directed=Counter()
 for t,row in enumerate(s):
  assert sorted(v for e in row for v in e)==list(range(n))
  for h,a in row:
   e=tuple(sorted((h,a))); assert e not in rounds[t//R];rounds[t//R][e]=t%R;directed[h,a]+=1
   for i,j,b in [(h,a,1),(a,h,0)]:venue[i].append(h);opp[i].append(j);flags[i].append(b)
 assert set(rounds[0])==set(rounds[1])==E
 assert directed==Counter({(i,j):1 for i in range(n) for j in range(n) if i!=j})
 for i in range(n):
  assert all(a!=b for a,b in zip(opp[i],opp[i][1:])); assert max(len(list(g)) for _,g in groupby(flags[i]))<=3;venue[i].append(i)
 return sum(D[a][b] for p in venue for a,b in zip(p,p[1:])),sum(rounds[0][e]!=rounds[1][e] for e in E)

def archive():
 configs={11:['witnesses.json'],12:['witnesses.json'],13:['witnesses.json'],14:['order_witnesses.json'],19:['witnesses.json','polished.json','extended.json','best_witnesses.json'],20:['mid_runs.json','target_runs.json','mid_witness.json'],21:['witnesses.json']}
 report={};matrices=set()
 for st,files in configs.items():
  ds={d['id']:d['distance'] for d in load(st,'instances.json')}
  for D in ds.values():
   n=len(D);assert all(D[i][i]==0 for i in range(n));assert all(D[i][j]==D[j][i]>=0 and all(D[i][j]<=D[i][k]+D[k][j] for k in range(n)) for i in range(n) for j in range(n));matrices.add(tuple(map(tuple,D)))
  for f in files:
   ws=load(st,f);ws=ws if isinstance(ws,list) else [ws]
   for w in ws:
    D=ds[w.get('instance',w.get('id','NL8'))];c,m=verify(w['schedule'],D);assert (c,m)==(w['cost'],w['deviation']);assert m<=w['budget']
   report[f'{st}/{f}']=len(ws)
 print('ARCHIVE',report,'records',sum(report.values()),'distinct distance matrices',len(matrices),flush=True)
 return report,len(matrices)

def small4():
 E=list(combinations(range(4),2)); F=[((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2))]; cuts=[{0},{1},{2},{3},{0,1},{0,2},{0,3}];vec=[set(),set()];counts=[0,0];raw=0
 for a,b in product(permutations(F),repeat=2):
  for bits in product((0,1),repeat=6):
   raw+=1;d=dict(zip(E,bits));s=[]
   for t,row in enumerate(a+b):s.append([(i,j) if d[i,j]^(t>=3) else (j,i) for i,j in row])
   try:verify(s,[[0]*4 for _ in range(4)])
   except AssertionError:continue
   paths=[[i]+[next(h for h,j in row if i in (h,j)) for row in s]+[i] for i in range(4)];c=Counter(tuple(sorted((u,v))) for path in paths for u,v in zip(path,path[1:]) if u!=v);v=tuple(c[e] for e in E)
   counts[1]+=1;vec[1].add(v)
   if a==b:counts[0]+=1;vec[0].add(v)
 def cross(v):return tuple(sum(w for w,(i,j) in zip(v,E) if (i in S)!=(j in S)) for S in cuts)
 mc=[cross(v) for v in vec[0]]; assert all(any(all(a<=b for a,b in zip(w,cross(v))) for w in mc) for v in vec[1]);assert raw==2304 and counts==[384,1536] and list(map(len,vec))==[126,243]
 print('K4',raw,counts,list(map(len,vec)),flush=True);return dict(raw=raw,valid=counts,distinct=list(map(len,vec)))

def moments():
 data=defaultdict(dict)
 for r in csv.DictReader(open(ROOT/'BC-PMTTP-stage10'/'spectra.csv')):data[int(r['class'])][int(r['deviation'])]=int(r['count'])
 n=8;R=n-1;m=n*R//2;A=m*(n-2);S=R*(n//2)*(n//2-1)//2;U=m*(m-1)//2-A-S
 f2=2*(Q(A,R*(R-1))+Q(S,R*(n-3))+Q(U*(n-4),R*(R-1)*(n-3)));mean=Q(m,R);var=f2+mean-mean**2
 for c,g in data.items():
  total=sum(g.values());assert total==31449600;assert Q(sum((m-b)*v for b,v in g.items()),total)==mean;assert Q(sum((m-b)*(m-b-1)*v for b,v in g.items()),total)==f2
  assert all(g[b]==0 for b in (1,2,3,5));assert sum(g.values())==total
 print('K8 moments',mean,f2,var,'all six classes',flush=True);return dict(mean_overlap=str(mean),factorial_second=str(f2),variance=str(var))
if __name__=='__main__':
 a,n=archive();r={'archive':a,'matrices':n,'four_team':small4(),'moments':moments()};(P/'audit_results.json').write_text(json.dumps(r,indent=2))
