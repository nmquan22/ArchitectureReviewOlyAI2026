import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.tensor([1,1,2]);y=torch.tensor([0,0,1]);time=torch.tensor([.2,1.4,2.]);pol=torch.tensor([1.,-1.,1.])
v=torch.zeros(3,2,3)
for b in range(3):
 weight=(1-(time-b).abs()).clamp_min(0)*pol
 v[b].view(-1).scatter_add_(0,y*3+x,weight)
assert torch.allclose(v.sum(),pol.sum())
print('voxel grid:',tuple(v.shape),'sum',v.sum().item())
