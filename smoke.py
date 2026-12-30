"""Exercise image decoding, TorchScript export and paired audit on random RGB patterns."""
import csv
from argparse import Namespace
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from afr.export import export
from paired import paired

root=Path('synthetic_only')
root.mkdir(exist_ok=True)
rng=np.random.default_rng(25)
torch.set_num_threads(2)
for model,size in [('A',3),('B',5)]:
    net=torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(size),torch.nn.Flatten())
    torch.jit.trace(net,torch.rand(1,3,112,112)).save(str(root/(model+'.pt')))
rows=[]
for user in range(10):
    for i in range(3 if user>=5 else user+4):
        role='bg' if user>=5 else 'seed' if i==0 else 'query'
        uid=f'u{user}_{i}'
        arr=rng.integers(0,256,(16,16,3),dtype=np.uint8)
        Image.fromarray(arr).save(root/(uid+'.png'))
        if role=='query': Image.fromarray(np.roll(arr,2,axis=1)).save(root/(uid+'_shift.png'))
        rows.append((role,uid,f'u{user}'))
for kind in ['clean','protected']:
    (root/kind).mkdir(exist_ok=True)
    manifest=root/(kind+'.csv')
    with manifest.open('w') as f:
        w=csv.writer(f)
        w.writerow(['role','id','user','path'])
        for role,uid,user in rows:
            suffix='_shift' if role=='query' and kind=='protected' else ''
            w.writerow([role,uid,user,uid+suffix+'.png'])
    for model in ['A','B']:
        export(Namespace(manifest=manifest,jit=str(root/(model+'.pt')),magface=None,
            size=112,batch=8,device='cpu',symmetric=False,bgr=False,out=root/kind/(model+'.npz')))
paired(root)
for kind in ['clean','protected']:
    for name,count in [('baseline',10),('pairs',20),('rounds',100)]:
        with (root/'results'/kind/(name+'.csv')).open() as f: data=list(csv.DictReader(f))
        assert len(data)==count
        if name=='pairs':
            assert all(float(x['extra'])==float(x['lost'])==0 for x in data if x['old']==x['new'])
print('PASS synthetic only: 2 conditions, 5 groups, 25 queries, 2 TorchScript models, 100 random repeats, zero same-model drift')
