import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
y=torch.tensor([-1.,0.,2.]);scale=torch.tensor([.5,1.,2.]);normal=torch.distributions.Normal(torch.zeros(3),scale)
p=normal.cdf(y+.5)-normal.cdf(y-.5);bits=-p.clamp_min(1e-9).log2()
assert (bits>=0).all()
print('quantized symbol bits:',bits.tolist())
