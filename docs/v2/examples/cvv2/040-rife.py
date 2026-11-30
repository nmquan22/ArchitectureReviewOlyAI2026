import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
a=torch.rand(1,3,4,4);b=torch.rand_like(a);logit=torch.zeros(1,1,4,4,requires_grad=True)
m=logit.sigmoid();out=m*a+(1-m)*b
(out-a).square().mean().backward()
assert logit.grad.abs().sum()>0
print('fusion gradient norm:',logit.grad.norm().item())
