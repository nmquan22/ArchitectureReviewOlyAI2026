import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.tensor([4,7,9,6,8]);keep=torch.tensor([1,0,1,1,1]).bool();dropped=x[keep];pos=torch.arange(len(dropped)).float()+torch.rand(len(dropped))*2
noisy=dropped[pos.argsort()]
assert len(noisy)<len(x)
print('monolingual denoising input/target:',noisy.tolist(),x.tolist())
