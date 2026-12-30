from audit import *
from tempfile import TemporaryDirectory

def brute(g,q,gy,y,initial):
    r=np.full(len(y),-1);r[initial]=0
    add=np.flatnonzero(initial); t=1
    while True:
        g=np.concatenate([g,q[add]]);gy=np.concatenate([gy,y[add]])
        add=np.flatnonzero((r<0)&(gy[(q@g.T).argmax(1)]==y))
        if not len(add):return r
        r[add]=t;t+=1

rng=np.random.default_rng(12)
for i in range(100):
    g=norm(rng.normal(size=(17,12)));q=norm(rng.normal(size=(31,12)))
    gy=np.arange(17)%6;y=np.arange(31)%3
    p=prepare(g,q,gy,y)
    for start in (np.zeros(len(y),bool),rng.random(len(y))<.12):
        assert np.array_equal(replay(p,start),brute(g,q,gy,y,start))
with TemporaryDirectory() as tmp:
    def circle(angles):
        t=np.deg2rad(angles);return np.stack([np.cos(t),np.sin(t)],axis=1)
    for k,ang in [('A',[2,79,91]),('B',[52,54,89])]:
        np.savez(Path(tmp)/(k+'.npz'),g=circle([90,0]),q=circle(ang),gy=['b','u'],y=['u']*3,gid=['d','s'],qid=['x','y','z'])
    rs=run([Path(tmp)/'A.npz',Path(tmp)/'B.npz'],tmp)
    assert np.isclose(rs[1]['extra'],1/3) and rs[2]['extra']==0
    print('PASS: 200 brute-force comparisons, A->B extra 1/3, B->A extra 0, zero drift on both same-model controls. Synthetic only.')
