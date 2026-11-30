import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
mu=torch.randn(2,4,8,8);logvar=torch.randn_like(mu).clamp(-4,1);z=mu+(.5*logvar).exp()*torch.randn_like(mu)
a=.6;zt=a**.5*z+(1-a)**.5*torch.randn_like(z)
kl=.5*(mu.square()+logvar.exp()-1-logvar).mean()
assert zt.shape==z.shape and kl>=0
print('latent shape / KL:',tuple(z.shape),kl.item())
