import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
conf=torch.tensor([[8.,1.,0.],[1.,7.,1.],[0.,1.,9.]]);n=conf.sum();obs=conf/n;exp=conf.sum(1)[:,None]*conf.sum(0)[None,:]/n**2
idx=torch.arange(3.);w=(idx[:,None]-idx[None,:]).square()/4;kappa=1-(w*obs).sum()/(w*exp).sum()
assert 0<kappa<1
print('quadratic weighted kappa:',kappa.item())
