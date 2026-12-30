from pathlib import Path
import numpy as np,cv2,torch,csv,sys
from PIL import Image
from skimage.transform import SimilarityTransform
sys.path.insert(0,'vendor')
from facenet_pytorch import MTCNN
from afr.export import read_manifest
torch.set_num_threads(2);cv2.setNumThreads(1)
det=MTCNN(device='cuda',select_largest=False,min_face_size=45)
src=Path('lfw_run');root=Path('aligned')
kind=sys.argv[1]
rows=read_manifest(src/(kind+'.csv'))
for name in ('input','output','gallery','clean','protected','inverted','checkpoints'):(root/name).mkdir(exist_ok=True,parents=True)
dst=np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]])
def warp(img,p,target,size):
 tr=SimilarityTransform();assert tr.estimate(p,target)
 return cv2.warpAffine(img,tr.params[:2],(size,size),borderMode=cv2.BORDER_REFLECT_101)
fallback=[]
todo=[]
for r in rows:
 original=src/r['path']
 path='gallery/'+r['id']+'.png'
 if kind=='protected' and r['role']=='query':path='output/'+r['id']+'.png'
 r['path']=path
 if not (root/path).exists():todo.append((r,original))
for i in range(0,len(todo),32):
 batch=todo[i:i+32]
 ims=[np.array(Image.open(p).convert('RGB').resize((250,250),Image.Resampling.LANCZOS)) for r,p in batch]
 boxes,probs,points=det.detect(np.stack(ims),landmarks=True)
 for (r,_),im,bb,pts in zip(batch,ims,boxes,points):
  if bb is None:
   fallback.append(r['id'])
   p=(dst-[56,71])*1.32+[125,133]
  else:
   idx=np.argmin(np.square((bb[:,:2]+bb[:,2:])/2-125).sum(1))
   p=pts[idx]
  if kind=='clean' and r['role']=='query':
   target=(dst-[56,71])*6.2+[512,558]
   Image.fromarray(warp(im,p,target,1024)).save(root/'input'/(r['id']+'.png'))
  Image.fromarray(warp(im,p,dst,112)).save(root/r['path'])
 if i%640==0:print(i,len(todo),len(fallback),flush=True)
with open(root/(kind+'.csv'),'w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
(root/(kind+'_fallback.txt')).write_text('\n'.join(fallback))
print('fallback',len(fallback))
