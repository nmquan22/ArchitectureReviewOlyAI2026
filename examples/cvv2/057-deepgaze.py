import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
s=torch.randn(1,8,8,requires_grad=True);y,x=torch.meshgrid(torch.arange(8.),torch.arange(8.),indexing='ij')
prior=-((x-3.5)**2+(y-3.5)**2)/8
logp=(s+prior).flatten(1).log_softmax(1);loss=-logp[0,3*8+4];loss.backward()
assert torch.allclose(logp.exp().sum(),torch.tensor(1.))
print('fixation NLL:',loss.item())
