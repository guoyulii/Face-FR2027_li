import sys,argparse,torch,csv
from pathlib import Path
import numpy as np
from PIL import Image
from torchvision import transforms
from afr.export import read_manifest
sys.path[:0]=['MagFace','vendor']
from MagFace.inference.network_inf import builder_inf
torch.set_num_threads(3)
root=Path(sys.argv[1])
kind=sys.argv[2]
depth=sys.argv[3]
rows=read_manifest(root/(kind+'.csv'))
key='MagFace'+depth
path=root/kind/(key+'.npz')
model=builder_inf(argparse.Namespace(arch='iresnet'+depth,embedding_size=512,resume='downloads/magface_r'+depth+'.pth',cpu_mode=True,gpu=0)).cuda().eval()
pre=transforms.Compose([transforms.Resize((112,112),interpolation=Image.BICUBIC),transforms.ToTensor()])
class Data(torch.utils.data.Dataset):
 def __len__(self):return len(rows)
 def __getitem__(self,i):
  with Image.open(root/rows[i]['path']) as img:return pre(img.convert('RGB'))
n=sum(r['role']!='query' for r in rows)
feats=[]
with torch.inference_mode():
 for i,t in enumerate(torch.utils.data.DataLoader(Data(),batch_size=64,num_workers=4)):
  v=model(t.cuda()).cpu().numpy()
  if not i:
   raw=np.stack([np.asarray(Image.open(root/r['path']).convert('RGB').resize((112,112),Image.BICUBIC),dtype='float32') for r in rows[:len(t)]])
   z=torch.from_numpy(raw).permute(0,3,1,2).contiguous()/255
   assert torch.equal(z,t)
   print('Max embedding deviation',abs(model(z.cuda()).cpu().numpy()-v).max(),flush=True)
  feats.append(v)
  if i%25==0:print(i,len(rows),flush=True)
F=np.concatenate(feats)
assert np.isfinite(F).all() and F.shape==(len(rows),512)
labels=np.array([r['user'] for r in rows]);ids=np.array([r['id'] for r in rows])
np.savez(path,g=F[:n],q=F[n:],gid=ids[:n],qid=ids[n:],gy=labels[:n],y=labels[n:])
print('saved',path,F.shape)
