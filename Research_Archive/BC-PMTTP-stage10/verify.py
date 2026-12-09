import csv
from collections import defaultdict
from pathlib import Path
P=Path(__file__).parent
read=lambda f:list(csv.DictReader(open(f)))
c=read(P/'classes.csv'); s=read(P/'spectra.csv'); refs=read(P/'representatives.csv')
assert len(c)==6 and sum(int(r['orbit']) for r in c)==6240
for r in c: assert int(r['orbit'])*int(r['automorphisms'])==40320
for r in c:
 k=r['class']; g={int(x['deviation']):int(x['count']) for x in s if x['class']==k}; assert sum(g.values())==31449600 and g[0]==1
 assert sum(b*v for b,v in g.items())==24*31449600
 assert g[4]==int(r['four_cycles']) and min(b for b,v in g.items() if b and v)==int(r['min_positive'])
 masks=[int(x['mask']) for x in refs if x['class']==k]; assert len(masks)==7 and sum(masks)==(1<<28)-1
 edges=[(i,j) for i in range(8) for j in range(i+1,8)]
 for mask in masks:
  assert sorted(v for i,e in enumerate(edges) if mask>>i&1 for v in e)==list(range(8))
 for a in range(7):
  for b in range(a): assert not masks[a]&masks[b]
print('All six class totals, orbit-stabilizer identities, first moments, four-cycle counts and representatives passed.')
