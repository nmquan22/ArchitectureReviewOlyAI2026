import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
grads=torch.tensor([[3.,4.],[.1,.2],[-2.,1.]]);C=1.;norm=grads.norm(dim=1,keepdim=True);clipped=grads*(C/norm.clamp_min(1e-8)).clamp(max=1)
noisy=(clipped.sum(0)+.5*C*torch.randn(2))/len(grads)
assert (clipped.norm(dim=1)<=C+1e-6).all()
print('noisyaveragegradient (no accountant):',noisy.tolist())
