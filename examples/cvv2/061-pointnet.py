import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(2,40,3);phi=nn.Sequential(nn.Linear(3,32),nn.ReLU(),nn.Linear(32,64))
h=phi(x);g=h.max(1).values;perm=torch.randperm(40)
assert torch.allclose(g,phi(x[:,perm]).max(1).values)
seg=nn.Linear(128,5)(torch.cat([h,g[:,None].expand(-1,40,-1)],-1))
assert seg.shape==(2,40,5)
print('global / point predictions:',tuple(g.shape),tuple(seg.shape))
