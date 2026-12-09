import json,numpy as np
from pathlib import Path
P=Path(__file__).parent
items=[]
for family in ['euclidean','outlier','clustered','linear']:
 for seed in range(100,105):
  r=np.random.default_rng(seed+1000*['euclidean','outlier','clustered','linear'].index(family))
  if family=='euclidean': p=r.uniform(0,1000,(8,2))
  elif family=='outlier': p=np.vstack([r.uniform(0,150,(7,2)),[1200,1200]])
  elif family=='clustered': p=np.vstack([r.uniform(0,150,(4,2)),r.uniform(0,150,(4,2))+900])
  else: p=np.column_stack([r.uniform(0,1000,8),np.zeros(8)])
  # independent stream per family/seed (family-specific RNG below in final revision)
  D=np.ceil(np.linalg.norm(p[:,None,:]-p[None,:,:],axis=2)).astype(int)
  assert np.all(D[:,:,None]<=D[:,None,:]+D[None,:,:])
  items.append(dict(id=f'{family}_8_{seed}',family=family,n=8,seed=seed,coordinates=p.tolist(),distance=D.tolist()))
(P/'instances.json').write_text(json.dumps(items))
