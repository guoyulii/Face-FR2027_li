"""Use a fixed CSV split. Requires a local TorchScript recognizer or the official MagFace dependencies."""
import argparse,csv
from pathlib import Path
import numpy as np

def read_manifest(path):
    with open(path,encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    if set(r['role'] for r in rows)!={'bg','seed','query'}:raise ValueError("roles")
    if len({r['id'] for r in rows})!=len(rows):raise ValueError("duplicate source ID")
    targets={r['user'] for r in rows if r['role']=='query'}
    seeds=[r['user'] for r in rows if r['role']=='seed']
    if set(seeds)!=targets or len(seeds)!=len(targets):raise ValueError("one clean seed per target required")
    if targets & {r['user'] for r in rows if r['role']=='bg'}:raise ValueError("target in background")
    return [r for role in ['bg','seed','query'] for r in rows if r['role']==role]

def export(a):
    import torch
    from PIL import Image
    rows=read_manifest(a.manifest)
    if a.magface:
        from MagFace.inference.network_inf import builder_inf
        model=builder_inf(argparse.Namespace(arch='iresnet100',embedding_size=512,resume=a.magface,cpu_mode=a.device=='cpu',gpu=int(a.device.split(':')[-1]) if ':' in a.device else 0))
    else:model=torch.jit.load(a.jit,map_location='cpu')
    model=model.to(a.device).eval()
    files=[(Path(a.manifest).parent/r['path']).resolve() for r in rows]
    if len(set(files))!=len(files):raise ValueError("duplicate paths")
    feats=[]
    with torch.inference_mode():
        for i in range(0,len(rows),a.batch):
            ims=[]
            for path in files[i:i+a.batch]:
                with Image.open(path) as im:
                    ims.append(np.asarray(im.convert('RGB').resize((a.size,a.size),Image.BICUBIC),dtype='float32'))
            t=torch.from_numpy(np.stack(ims)).permute(0,3,1,2).to(a.device)/255
            if a.bgr:t=t[:,[2,1,0]]
            if a.symmetric:t=t*2-1
            v=model(t.contiguous())
            if v.ndim!=2 or len(v)!=len(ims):raise ValueError('expected N x D embeddings')
            feats.append(v.float().cpu().numpy())
    F=np.concatenate(feats); n=sum(r['role']!='query' for r in rows)
    ids=np.array([r['id'] for r in rows]);ys=np.array([r['user'] for r in rows])
    np.savez(a.out,g=F[:n],q=F[n:],gid=ids[:n],qid=ids[n:],gy=ys[:n],y=ys[n:])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('out')
    m=p.add_mutually_exclusive_group(required=True);m.add_argument('--jit');m.add_argument('--magface')
    p.add_argument('--batch',type=int,default=16);p.add_argument('--size',type=int,default=112)
    p.add_argument('--device',default='cuda:0');p.add_argument('--symmetric',action='store_true');p.add_argument('--bgr',action='store_true')
    export(p.parse_args())
