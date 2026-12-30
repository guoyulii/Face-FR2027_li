import torch,random,numpy as np,yaml,argparse
from adversarial_optimization import DivTrackee
from pathlib import Path
torch.manual_seed(25);np.random.seed(25);random.seed(25)
a=argparse.Namespace(**yaml.safe_load(open('config.yaml')))
assert sorted(p.stem for p in Path(a.data_dir).glob('*.png'))==Path('../aligned/latent_order.txt').read_text().splitlines()
DivTrackee(a).run()
