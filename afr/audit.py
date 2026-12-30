"""Offline privacy audit on aligned, consented benchmark embeddings. No image search service."""
import argparse,csv,itertools
from pathlib import Path
import numpy as np

def norm(x):
    x=np.asarray(x,dtype=np.float64)
    n=np.linalg.norm(x,axis=1,keepdims=True)
    if not np.isfinite(n).all() or (n==0).any(): raise ValueError("invalid features")
    return x/n

def prepare(g,q,gy,y):
    # Fixed background gallery precedes seeds. Keep only the best initial score.
    g,q=norm(g),norm(q)
    best=[]; label=[]
    for i in range(0,len(q),128):
        s=q[i:i+128]@g.T
        j=s.argmax(1)
        best.extend(s.max(1));label.extend(gy[j])
    return np.asarray(best),np.asarray(label),q@q.T,y

def replay(p,start=None):
    # Synchronous verified additions. A positive round is first exposure, zero is inherited.
    score,lab,s,y=p
    score=score.copy();lab=lab.copy()
    r=np.full(len(y),-1)
    added=np.flatnonzero(start) if start is not None else np.array([],dtype=int)
    r[added]=0
    t=1
    while True:
        if len(added):
            a=s[:,added]; j=added[a.argmax(1)]; v=a.max(1)
            change=v>score
            score[change]=v[change];lab[change]=y[j[change]]
        added=np.flatnonzero((r<0)&(lab==y))
        if not len(added): return r
        r[added]=t;t+=1

def write(out,name,rows):
    with (out/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run(files,out,reps=100,seed=25):
    if reps<1: raise ValueError("positive repetitions required")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    models={};rng=np.random.default_rng(seed)
    for path in files:
        with np.load(path,allow_pickle=False) as d:
            meta=[d[k].astype(str) for k in ('gid','qid','gy','y')]
            if models and not all(np.array_equal(x,z) for x,z in zip(meta,ref)):
                raise ValueError("unaligned IDs, labels or split")
            ref=meta;gid,qid,gy,y=ref
            if len(set(gid)|set(qid))!=len(gid)+len(qid): raise ValueError("overlap or duplicate IDs")
            if len(gy)!=len(gid) or len(y)!=len(qid) or len(d['g'])!=len(gy) or len(d['q'])!=len(y): raise ValueError("length")
            if not set(y)<=set(gy) or not set(gy)-set(y):raise ValueError("missing reference or distractors")
            key=Path(path).stem
            if key in models: raise ValueError("use distinct model filenames")
            models[key]=prepare(d['g'],d['q'],gy,y)
    base={k:replay(v) for k,v in models.items()}
    groups={u:y==u for u in np.unique(y)}
    stats=[]; rows=[];logs=[]
    for k,r in base.items():
        for u,m in groups.items():
            stats.append(dict(model=k,user=u,n=int(m.sum()),static=float((r[m]==1).mean()),dynamic=float((r[m]>0).mean())))
    for a,b in itertools.product(models,repeat=2):
        A=base[a]>0; B=base[b]>0; U=A|B
        r=replay(models[b],A); H=r>=0; extra=H&~U; lost=U&~H
        if a==b and not np.array_equal(H,U): raise AssertionError("same model drift")
        # Equal per-identity reference count, sampled only outside B to match novelty.
        choices=[(np.flatnonzero(m&~B),int((m&A&~B).sum())) for m in groups.values()]
        null=[]
        for _ in range(reps):
            start=A&B
            for pool,n in choices:
                if n: start[rng.choice(pool,n,replace=False)]=True
            null.append((replay(models[b],start)>=0)&~(B|start))
        null=np.array(null)
        for u,m in groups.items():
            rand=null[:,m].mean(1)
            freq=lambda x:float(x[m].mean())
            rows.append(dict(old=a,new=b,user=u,n=int(m.sum()),union=freq(U),inherited=freq(H),
                extra=freq(extra),lost=freq(lost),net=freq(extra)-freq(lost),
                first_wave=freq(extra&(r==1)),later=freq(extra&(r>1)),
                random_extra=float(rand.mean()),excess=freq(extra)-float(rand.mean()),
                outside_union=int((m&~U).sum()),new_refs=int((m&A&~B).sum())))
        for i in range(len(y)):
            logs.append(dict(old=a,new=b,user=y[i],id=qid[i],round_A=base[a][i],round_B=base[b][i],
                round_inherited=r[i],extra=int(extra[i]),lost=int(lost[i])))
    write(out,'baseline.csv',stats);write(out,'pairs.csv',rows);write(out,'rounds.csv',logs)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('models',nargs='+');p.add_argument('--out',required=True)
    p.add_argument('--reps',type=int,default=100);p.add_argument('--seed',type=int,default=25)
    a=p.parse_args();run(a.models,a.out,a.reps,a.seed)
