import numpy as np
import sys,csv
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
root=Path(sys.argv[1])
for kind in sys.argv[2:]:
 rounds=list(csv.DictReader(open(root/'results'/kind/'rounds.csv')))
 for p in sorted((root/kind).glob('*.npz')):
  data=np.load(p)
  g,gy,q,y=[data[k] for k in ['g','gy','q','y']]
  r=np.full(len(y),-1);it=1
  while True:
   pred=KNeighborsClassifier(n_neighbors=1,metric='cosine',n_jobs=1).fit(g,gy).predict(q)
   add=(pred==y)&(r<0)
   if not add.any():break
   r[add]=it;it+=1
   g=np.vstack([g,q[add]]);gy=np.r_[gy,y[add]]
  a=np.array([int(x['round_A']) for x in rounds if x['old']==x['new']==p.stem])
  assert np.array_equal(r,a)
  print(kind,p.stem,'exact sklearn replay',len(y),'static',sum(r==1),'dynamic',sum(r>=1),'rounds',it-1)
