"""Create once from aligned FaceScrub in ImageFolder format."""
import argparse,csv,hashlib,os
from pathlib import Path
from PIL import Image
import torch
from torchvision.datasets import ImageFolder

def split(src,out,targets_count=5,queries=None,minimum=2,seed=25):
    if targets_count < 1 or minimum < 2 or (queries is not None and queries<1): raise ValueError("invalid split sizes")
    ds=ImageFolder(src.resolve())
    groups={}
    for j,(_,c) in enumerate(ds.samples):groups.setdefault(c,[]).append(j)
    def shuffle(items):
        return [items[i] for i in torch.randperm(len(items),generator=rng).tolist()]
    rng=torch.Generator().manual_seed(seed)
    targets=sorted(shuffle([c for c,v in groups.items() if len(v)>=max(minimum,(queries or 1)+1)])[:targets_count])
    if len(targets)!=targets_count:raise ValueError('too few eligible identities')
    rng.manual_seed(seed)
    bg=[j for j in shuffle(list(range(len(ds))))[:int(.7*len(ds))] if ds.samples[j][1] not in targets]
    if not bg:raise ValueError('empty background')
    rng.manual_seed(seed)
    order=[shuffle(groups[c])[:queries+1 if queries else None] for c in targets]
    roles=[('bg',bg),('seed',[v[0] for v in order]),('query',sorted(j for v in order for j in v[1:]))]
    out.mkdir(parents=True,exist_ok=False)
    for name in ['input','output','checkpoints','inverted']:(out/name).mkdir()
    clean=[];protected=[];seen=set()
    for role,idx in roles:
        for i,j in enumerate(idx):
            path,c=ds.samples[j]
            uid=f'p{j:09d}'
            with Image.open(path) as im:
                im=im.convert('RGB')
                digest=hashlib.sha256(str(im.size).encode()+im.tobytes()).digest()
                if digest in seen:raise ValueError('duplicate decoded image '+uid)
                seen.add(digest)
                if role=='query':im.save(out/'input'/(uid+'.png'))
            row=[role,uid,f'u{c:05d}',os.path.relpath(path,out)]
            clean.append(row)
            protected.append(row if role!='query' else row[:3]+[f'output/{i}_00059.png'])
    for kind,rows in [('clean',clean),('protected',protected)]:
        with (out/(kind+'.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['role','id','user','path']);w.writerows(rows)
        (out/kind).mkdir()
    print([(role,len(idx)) for role,idx in roles])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--targets',type=int,default=5)
    p.add_argument('--queries',type=int)
    p.add_argument('--minimum',type=int,default=2)
    p.add_argument('--seed',type=int,default=25)
    args=p.parse_args();split(args.src,args.out,args.targets,args.queries,args.minimum,args.seed)
