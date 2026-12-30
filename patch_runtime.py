import shutil,subprocess
from pathlib import Path
if subprocess.check_output(['git','-C','upstream','rev-parse','HEAD'],text=True).strip()!='f88880ddb24cdd0810744d671161e609e1682b1a':
    raise RuntimeError("Unexpected DivTrackee revision")
root=Path("runtime")
root.mkdir(exist_ok=False)
for name in ["criteria","utils","clip"]:
    shutil.copytree(Path("upstream")/name,root/name,ignore=shutil.ignore_patterns("__pycache__"))
(root/"utils/__init__.py").touch()
(root/"models").mkdir()
(root/"models/__init__.py").touch()
(root/"models/stylegan2").symlink_to("../../e4e/models/stylegan2",target_is_directory=True)
(root/"pretrained_models").mkdir()
for name in ["tune.py","protect.py","config.yaml"]:shutil.copy2(name,root)
s=Path("upstream/pivot_tuning.py").read_text()
s=s.replace("torch.save(G_,","torch.save(G_.state_dict(),").replace(", range=",", value_range=")
s=s.replace("self.noise_save.append(noises)",'self.noise_save.append(noise_)\n            torch.save(noise_, f"{self.checkpoint_dir}/{image_name}.noise")')
s=s.replace('lpips.LPIPS(net="vgg").cuda()', 'lpips.LPIPS(net="vgg").cuda().eval().requires_grad_(False)')
(root/"pivot_tuning.py").write_text(s)
from pathlib import Path
p=Path('runtime/adversarial_optimization.py')
s=Path('upstream/adversarial_optimization.py').read_text()
s=s.replace('self.noi = torch.load(args.noise_path)','self.checkpoint_dir = args.checkpoint_dir')
s=s.replace('g_ema = torch.load(self.generators[ff]).eval()', '''stem = os.path.basename(path).split('.')[0]
                ck = os.path.join(self.checkpoint_dir,stem)
                import time
                for _ in range(720):
                    if os.path.isfile(ck+'.noise'):
                        time.sleep(1)
                        break
                    time.sleep(5)
                else: raise TimeoutError(ck)
                g_ema = Generator(1024,512,8)
                g_ema.load_state_dict(torch.load(ck+'.pt',map_location='cpu',weights_only=True))
                g_ema = g_ema.eval().cuda().requires_grad_(False)
                noises = [x.cuda() for x in torch.load(ck+'.noise',map_location='cpu',weights_only=True)]''')
s=s.replace('_,latent_cl, noisss = self.process_latent(latent, self.noi[ff])','latent,latent_cl, noisss = self.process_latent(latent, noises)')
s=s.replace('range=(0, 1)','value_range=(0, 1)').replace('latent.grad[0][0:8] = torch.zeros(8,512)','latent.grad[0][0:8].zero_()')
s=s.replace('loss.backward()', 'if not torch.isfinite(loss): raise ValueError((ff,i,"non-finite loss"))\n                loss.backward()')
s=s.replace('self.output_dir = args.output_dir','''self.output_dir = args.output_dir
        for m in (self.fr_model_152, self.fr_model_facenet, self.fr_model_50, self.nce_loss.model):
            m.eval().requires_grad_(False)
        from functools import lru_cache
        self.nce_loss.get_text_features=lru_cache(maxsize=4)(self.nce_loss.get_text_features)
        assert len(self.latents)==len(self.path)''')
s=s.replace('from utils import *','from utils import *\nimport os')
p.write_text(s)
p=Path('runtime/utils/divtrackee_utils.py')
s=Path('upstream/utils/divtrackee_utils.py').read_text().replace('return boxes[0]','return boxes[0] if boxes is not None else None').replace('np.random.choice(image_paths)','np.random.choice(sorted(image_paths))')
p.write_text(s)

s=s.replace("return boxes[0] if boxes is not None else None", """if boxes is None: return None
    for b in boxes:
        if min(b)>=0 and b[2]<=image.width and b[3]<=image.height: return b
    return np.clip(boxes[0],0,[image.width,image.height,image.width,image.height])""")
p.write_text(s)
