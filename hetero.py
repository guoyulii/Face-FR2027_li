import sys,torch,os
import numpy as np
from PIL import Image
from pathlib import Path
from afr.export import read_manifest
from extended.mobile import MobileFaceNet
sys.path.insert(0,'vendor')
from facenet_pytorch import InceptionResnetV1
root=Path(sys.argv[1]);dest=Path(sys.argv[2]);name=sys.argv[3]
torch.set_num_threads(2)
if name=='MobileFace':
 model=MobileFaceNet(512);weights='runtime/models/mobile_face.pth';size=112
else:
 assert name in ['VGGFace','WebFace']
 weights='downloads/'+('20180408-102900-casia-webface.pt' if name=='WebFace' else '20180402-114759-vggface2.pt')
 model=InceptionResnetV1(classify=True,num_classes=10575 if name=='WebFace' else 8631)
 model.classify=False;size=160
state=torch.load(weights,map_location='cpu',weights_only=True)
print(name,model.load_state_dict(state,strict=True),flush=True)
model.cuda().eval()
a,b=[read_manifest(root/(k+'.csv')) for k in ('clean','protected')]
assert len(a)==len(b)
for x,y in zip(a,b):
 assert all(x[k]==y[k] for k in ('id','role','user'))
 assert (x['path']==y['path'])==(x['role']!='query')
n=sum(r['role']!='query' for r in a)
rows=a+b[n:]
class Data(torch.utils.data.Dataset):
 def __len__(self):return len(rows)
 def __getitem__(self,i):
  with Image.open(root/rows[i]['path']) as im:
   x=torch.from_numpy(np.array(im.convert('RGB').resize((size,size),Image.Resampling.BICUBIC))).permute(2,0,1).float()
   return (x-127.5)/(127.5 if size==112 else 128)
with torch.inference_mode():
 F=np.concatenate([model(t.cuda()).cpu().numpy() for t in torch.utils.data.DataLoader(Data(),batch_size=64,num_workers=3)])
assert F.shape==(len(rows),512) and np.isfinite(F).all()
labels=np.array([r['user'] for r in a]);ids=np.array([r['id'] for r in a])
for k,q in [('clean',F[n:len(a)]),('protected',F[len(a):])]:
 (dest/k).mkdir(exist_ok=True,parents=True)
 np.savez(dest/k/(name+'.npz'),g=F[:n],q=q,gid=ids[:n],qid=ids[n:],gy=labels[:n],y=labels[n:])
print('OK',name,n,len(a)-n)
