import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(5,12);base=nn.Linear(12,8,bias=False);base.weight.requires_grad_(False);A=nn.Parameter(torch.randn(3,12)*.01);B=nn.Parameter(torch.zeros(8,3))
y=base(x)+(x@A.T)@B.T;assert torch.equal(y,base(x))
y.square().mean().backward();assert B.grad.abs().sum()>0 and A.grad.abs().sum()==0
print('LoRA parameters / full:',A.numel()+B.numel(),base.weight.numel())
