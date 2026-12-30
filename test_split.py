import tempfile
from pathlib import Path
from split import split
from afr.export import read_manifest
from PIL import Image
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)
    for i in range(10):
        sub=p/'src'/str(i)
        sub.mkdir(parents=True)
        for j in range(6):Image.new('RGB',(12,12),(i,j,1)).save(sub/f'{j}.png')
    for d in ['a','b']:
        split(p/'src',p/d)
        a,b=[read_manifest(p/d/(k+'.csv')) for k in ['clean','protected']]
        assert len(a)==len(b)
        for x,y in zip(a,b):
            assert all(x[k]==y[k] for k in ['id','role','user'])
            assert (x==y)==(x['role']!='query')
        assert sorted(x['id'] for x in a if x['role']=='query')==sorted(f.stem for f in (p/d/'input').glob('*.png'))
    for k in ['clean.csv','protected.csv']:
        assert (p/'a'/k).read_bytes()==(p/'b'/k).read_bytes()
    print('PASS reproducible split and query-only staging on synthetic images')
    split(p/'src',p/'balanced',targets_count=6,queries=3)
    data=read_manifest(p/'balanced/clean.csv')
    from collections import Counter
    assert sorted(Counter(r['user'] for r in data if r['role']=='query').values())==[3]*6
    assert len([r for r in data if r['role']=='seed'])==6
    print('PASS fixed query counts and disjoint backgrounds')
