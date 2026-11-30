import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
z=torch.randn(5,4); shifted=z+7
energy=lambda x:-torch.logsumexp(x,dim=-1)
assert torch.allclose(z.softmax(-1),shifted.softmax(-1),atol=1e-6)
assert torch.allclose(energy(shifted),energy(z)-7)
print('energy shift',(energy(shifted)-energy(z)).tolist())
