import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
theta=nn.Parameter(torch.tensor([1.2,1.2]))
anchor=torch.tensor([1.,1.]); fisher=torch.tensor([100.,1.])
penalty=.5*(fisher*(theta-anchor).square()).sum()
penalty.backward()
assert theta.grad[0]>50*theta.grad[1]
print('protected-direction gradients',theta.grad.tolist())
