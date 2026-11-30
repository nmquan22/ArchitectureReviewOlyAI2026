import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
f=nn.Linear(8,8);g=nn.Linear(8,8);x1=torch.randn(3,8);x2=torch.randn(3,8)
y1=x1+f(x2);y2=x2+g(y1);r2=y2-g(y1);r1=y1-f(r2)
assert torch.allclose(r1,x1,atol=1e-6) and torch.allclose(r2,x2,atol=1e-6)
print('reversible reconstruction error:',(r1-x1).abs().max().item())
