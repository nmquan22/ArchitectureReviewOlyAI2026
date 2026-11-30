import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(8,4);net=nn.Linear(5,4)
def f(x,t):
 skip=1/(1+t*t);out=t/(1+t*t).sqrt();return skip*x+out*net(torch.cat([x,t.expand(len(x),1)],-1))
assert torch.equal(f(x,torch.tensor(0.)),x)
y=f(x,torch.tensor(.5));target=f(x+.01*torch.randn_like(x),torch.tensor(.49)).detach();loss=F.mse_loss(y,target);loss.backward()
print('consistency toy loss:',loss.item())
