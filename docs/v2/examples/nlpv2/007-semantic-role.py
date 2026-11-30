import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
h=torch.randn(4,12); src=torch.tensor([0,1,2]);dst=torch.tensor([1,2,3])
W=nn.Parameter(torch.randn(2,12,12)*.1);direction=torch.tensor([0,1,0])
messages=torch.einsum('ed,edh->eh',h[src],W[direction])
gate=nn.Linear(24,1)(torch.cat([h[src],h[dst]],-1)).sigmoid()
agg=torch.zeros_like(h).index_add(0,dst,messages*gate)
out=F.relu(h+agg);out.sum().backward();print(out.shape)
