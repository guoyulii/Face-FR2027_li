"""Run from ROOT/{clean,protected}/MODEL.npz. Keep synthetic data separate."""
from pathlib import Path
import argparse,csv,hashlib
import numpy as np
from afr.audit import run,write

def paired(root):
    files={k:sorted((root/k).glob('*.npz')) for k in ('clean','protected')}
    clean,protected=files.values()
    if len(clean)<2 or [p.name for p in clean]!=[p.name for p in protected]:
        raise ValueError('Need matching sets of at least two models')
    hashes=[]
    for a,b in zip(clean,protected):
        with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
            for key in ('gid','qid','gy','y'):
                if not np.array_equal(x[key].astype(str),y[key].astype(str)): raise ValueError((a,b,key))
            if x['q'].shape!=y['q'].shape or not np.allclose(x['g'],y['g'],rtol=1e-4,atol=1e-6):
                raise ValueError('Gallery or dimensions changed: '+a.name)
            if len(set(x['y']))<1 or any(sum(x['gy']==u)!=1 for u in set(x['y'])):
                raise ValueError('Expected target identities with one seed each')
            for d,path in ((x,a),(y,b)):
                f=np.vstack((d['g'],d['q']))
                if len(np.unique(f,axis=0))!=len(f):raise ValueError('Duplicate features: '+str(path))
                hashes.append(dict(file=str(path.relative_to(root)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    out=root/'results'
    out.mkdir(exist_ok=True)
    write(out,'inputs.csv',hashes)
    for kind,paths in files.items():
        dest=out/kind
        run(paths,dest,100,25)
        for name,keys in [('baseline',['model']),('pairs',['old','new'])]:
            with (dest/(name+'.csv')).open() as f: rows=list(csv.DictReader(f))
            summary=[]
            for group in sorted(set(tuple(r[k] for k in keys) for r in rows)):
                items=[r for r in rows if tuple(r[k] for k in keys)==group]
                n=[int(r['n']) for r in items]
                row=dict(zip(keys,group),n=sum(n))
                for k in items[0]:
                    if k in keys+['user','n']:continue
                    vals=[float(r[k]) for r in items]
                    if k in ('outside_union','new_refs'):row[k]=int(sum(vals))
                    else:
                        row[k+'_macro']=np.mean(vals)
                        row[k+'_micro']=np.average(vals,weights=n)
                summary.append(row)
            write(dest,name+'_summary.csv',summary)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    paired(ap.parse_args().root)
