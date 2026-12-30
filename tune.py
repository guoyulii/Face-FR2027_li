import random,torch,numpy as np,yaml,argparse
from pathlib import Path
from pivot_tuning import GeneratorTuning
from torchvision import transforms
from utils.ImagesDataset import ImagesDataset
from torch.utils.data import DataLoader
torch.manual_seed(25);random.seed(25);np.random.seed(25)
a=argparse.Namespace(**yaml.safe_load(open('config.yaml')))
ds=ImagesDataset(a.data_dir,transforms.Compose([transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)]))
assert [v[0] for v in ds.source_paths]==Path('../aligned/latent_order.txt').read_text().splitlines()
a.dataloader=DataLoader(ds,batch_size=1,shuffle=False)
GeneratorTuning(a).run()
