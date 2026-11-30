import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
z=torch.randn(5,3,requires_grad=True); y=torch.tensor([0,0,1,2,2])
counts=torch.tensor([100.,20.,3.])
bal=F.cross_entropy(z+counts.log(),y)
weighted=F.cross_entropy(z,y,weight=1/counts)
g1=torch.autograd.grad(bal,z,retain_graph=True)[0]
g2=torch.autograd.grad(weighted,z)[0]
assert not torch.allclose(g1,g2)
print('gradient difference',(g1-g2).norm().item())
