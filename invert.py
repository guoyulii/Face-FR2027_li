from pathlib import Path
import sys,torch
from argparse import Namespace
from PIL import Image
from torchvision import transforms
from models.encoders.psp_encoders import Encoder4Editing
root=Path(sys.argv[1])
paths=sorted((root/'input').glob('*.png'))
assert paths
ckpt=torch.load('downloads/e4e_ffhq_encode.pt',map_location='cpu',weights_only=True)
print(list(ckpt.keys()),ckpt['latent_avg'].shape)
net=Encoder4Editing(50,'ir_se',Namespace(stylegan_size=1024))
net.load_state_dict({k[8:]:v for k,v in ckpt['state_dict'].items() if k.startswith('encoder.')})
avg=ckpt['latent_avg'].cuda()
del ckpt
net=net.cuda().eval()
pre=transforms.Compose([transforms.Resize((256,256)),transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])
with torch.inference_mode():
 latents=[]
 for i in range(0,len(paths),4):
  batch=torch.stack([pre(Image.open(p).convert('RGB')) for p in paths[i:i+4]]).cuda()
  latents.append((net(batch)+avg).cpu())
 w=torch.cat(latents)
 assert w.shape==(len(paths),18,512) and torch.isfinite(w).all()
 torch.save(w,root/'latents.pt')
 (root/'latent_order.txt').write_text('\n'.join(p.stem for p in paths))
 print(w.shape)
