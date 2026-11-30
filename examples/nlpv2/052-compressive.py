import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(1,8,16);c=x.reshape(1,2,4,16).mean(2);shuffled=x.reshape(1,2,4,16)[:,:,torch.tensor([2,0,3,1])].mean(2)
assert torch.allclose(c,shuffled,atol=1e-6) and c.shape==(1,2,16)
print('compressed memory:',tuple(c.shape),'within-block order lost')
