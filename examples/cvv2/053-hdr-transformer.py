import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
rad=torch.linspace(.05,2,32);t=torch.tensor([.2,.5,1.])[:,None]
ldr=(t*rad).clamp(0,1);weight=(1-(2*ldr-1).abs()).clamp_min(0)
hat=((weight*ldr/t).sum(0)/weight.sum(0).clamp_min(1e-8))
assert torch.allclose(hat,rad,atol=1e-5)
print('radiance recovery max error:',(hat-rad).abs().max().item())
