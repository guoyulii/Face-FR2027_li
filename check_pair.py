"""Regression checks for misaligned or leaking paired NPZ inputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from paired import paired
import shutil
with TemporaryDirectory() as tmp:
    root=Path(tmp)
    for kind in ['clean','protected']:
        shutil.copytree(Path('synthetic_only')/kind,root/kind)
    path=root/'protected/B.npz'
    with np.load(path) as f:src=dict(f)
    for key in ['qid','g','q']:
        d={k:v.copy() for k,v in src.items()}
        if key=='qid':d[key]=d[key][::-1]
        elif key=='g':d[key][0,0]+=1
        else:d[key][0]=d[key][1]
        np.savez(path,**d)
        try:paired(root)
        except ValueError:continue
        raise AssertionError(key)
    print('PASS rejected permuted query IDs, modified gallery and duplicate query features')
