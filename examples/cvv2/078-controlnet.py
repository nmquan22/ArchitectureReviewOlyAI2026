import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(2,8,4,4);hint=torch.randn_like(x);copy=nn.Conv2d(8,8,3,padding=1);zero=nn.Conv2d(8,8,1)
nn.init.zeros_(zero.weight);nn.init.zeros_(zero.bias);base=x.detach();y=base+zero(copy(hint))
assert torch.equal(y,base)
y.square().mean().backward();assert zero.weight.grad.abs().sum()>0
print('zero projection gradient:',zero.weight.grad.norm().item())
