import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
q=F.normalize(torch.randn(5,12),dim=-1)
p=F.normalize(torch.randn(3,12),dim=-1)
log_scale=nn.Parameter(torch.tensor(1.))
z=log_scale.exp()*(q@p.T)
loss=F.cross_entropy(z,torch.tensor([0,1,2,1,0])); loss.backward()
assert log_scale.grad is not None
print('scale gradient',log_scale.grad.item())
