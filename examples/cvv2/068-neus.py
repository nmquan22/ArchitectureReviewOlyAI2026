import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(50,3,requires_grad=True);sdf=x.norm(dim=-1)-1
n=torch.autograd.grad(sdf.sum(),x,create_graph=True)[0];eik=(n.norm(dim=-1)-1).square().mean()
assert eik<1e-10
print('sphere eikonal loss:',eik.item())
