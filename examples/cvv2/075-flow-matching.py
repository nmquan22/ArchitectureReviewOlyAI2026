import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x0=torch.randn(16,2);x1=torch.randn(16,2)+2;t=torch.rand(16,1);xt=(1-t)*x0+t*x1;target=x1-x0
net=nn.Sequential(nn.Linear(3,32),nn.SiLU(),nn.Linear(32,2));loss=F.mse_loss(net(torch.cat([xt,t],-1)),target);loss.backward()
assert torch.allclose(x0+target,x1,atol=1e-6)
print('conditional velocity loss:',loss.item())
