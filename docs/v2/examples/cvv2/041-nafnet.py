import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(1,8,8,8);conv=nn.Conv2d(8,16,1);beta=nn.Parameter(torch.zeros(1,8,1,1))
a,b=conv(x).chunk(2,1);y=x+beta*(a*b)
assert torch.equal(x,y)
y.square().mean().backward();assert beta.grad.abs().sum()>0
print('initial residual scale gradient:',beta.grad.norm().item())
