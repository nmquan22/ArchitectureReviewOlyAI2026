import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
d,o,n=12,8,4;W=torch.randn(o,d);K=torch.randn(d,n);target=torch.randn(o,n);R=target-W@K;C=2*torch.eye(d)
delta=torch.linalg.solve(C+K@K.T,K@R.T).T;before=(W@K-target).square().mean();after=((W+delta)@K-target).square().mean()
assert after<before
other=torch.randn(d,10);drift=(delta@other).square().mean()
print('editMSE before/after;offkeydrift:',before.item(),after.item(),drift.item())
