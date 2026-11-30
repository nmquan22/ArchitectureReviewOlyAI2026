import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
f=torch.randn(4,1,8,12,6,7)
cost=f.var(0,unbiased=False)
assert torch.allclose(cost,f[[2,0,3,1]].var(0,unbiased=False),atol=1e-6)
p=nn.Conv3d(8,1,3,padding=1)(cost).squeeze(1).softmax(1)
d=(p*torch.linspace(1,5,12)[None,:,None,None]).sum(1)
assert d.shape==(1,6,7)
print('depth range:',d.min().item(),d.max().item())
