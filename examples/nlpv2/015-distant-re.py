import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(6,20);r=torch.randn(3,20)
a=(x@r.T).softmax(0);bag=a.T@x
perm=torch.randperm(6);again=(x[perm]@r.T).softmax(0).T@x[perm]
assert torch.allclose(bag,again,atol=1e-6)
print('relation-specific bag vectors:',tuple(bag.shape))
