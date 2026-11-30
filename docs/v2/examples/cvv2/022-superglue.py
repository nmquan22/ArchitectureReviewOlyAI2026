import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
z=torch.randn(5,6)
for _ in range(80):
 z=z-torch.logsumexp(z,1,keepdim=True)-torch.log(torch.tensor(5.))
 z=z-torch.logsumexp(z,0,keepdim=True)-torch.log(torch.tensor(6.))
p=z.exp()
assert torch.allclose(p.sum(0),torch.ones(6)/6,atol=1e-5)
assert torch.allclose(p.sum(1),torch.ones(5)/5,atol=1e-5)
print('transport mass:',p.sum().item())
