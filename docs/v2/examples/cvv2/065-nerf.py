import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
sigma=F.softplus(torch.randn(10,requires_grad=True));delta=torch.full((10,),.1);rgb=torch.rand(10,3)
a=1-torch.exp(-sigma*delta);T=torch.cumprod(torch.cat([torch.ones(1),1-a+1e-10]),0)[:-1]
w=T*a;color=(w[:,None]*rgb).sum(0);color.sum().backward()
assert w.sum()<=1.00001
print('rendered color / opacity:',color.tolist(),w.sum().item())
