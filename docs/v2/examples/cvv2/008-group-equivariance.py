import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
conv=nn.Conv2d(1,4,3,padding=1)
x=torch.randn(2,1,12,12)
def invariant(z):
    feats=[conv(torch.rot90(z,k,(-2,-1))).mean((-2,-1)) for k in range(4)]
    return torch.stack(feats).mean(0)
a=invariant(x); b=invariant(torch.rot90(x,1,(-2,-1)))
assert torch.allclose(a,b,atol=1e-6)
print('C4 invariant discrepancy',(a-b).abs().max().item())
