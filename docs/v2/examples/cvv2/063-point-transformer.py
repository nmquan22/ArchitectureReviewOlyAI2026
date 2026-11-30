import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
n,k,c=5,4,16;query=torch.randn(n,1,c);neighbor=torch.randn(n,k,c);rel=torch.randn(n,k,3)
pos=nn.Linear(3,c)(rel);a=nn.Linear(c,c)(query-neighbor+pos).softmax(1)
y=(a*(neighbor+pos)).sum(1)
assert torch.allclose(a.sum(1),torch.ones(n,c),atol=1e-6)
print('vector attention output:',tuple(y.shape))
