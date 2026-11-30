import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
q=torch.randn(6,8)*.2;k=torch.randn(7,8)*.2;v=torch.randn(7,5);omega=torch.randn(8,32)
def phi(x):return torch.exp(x@omega-x.square().sum(-1,keepdim=True)/2)/32**.5
pq,pk=phi(q),phi(k);kernel=pq@pk.T
explicit=(kernel@v)/kernel.sum(1,keepdim=True);assoc=(pq@(pk.T@v))/(pq@pk.sum(0))[:,None]
assert torch.allclose(explicit,assoc,atol=1e-5)
print('associative feature attention error:',(explicit-assoc).abs().max().item())
