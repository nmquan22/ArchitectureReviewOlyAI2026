import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
z=torch.randn(12,8,requires_grad=True); zp=z+.1*torch.randn_like(z)
inv=F.mse_loss(z,zp)
var=(F.relu(1-(z.var(0,unbiased=False)+1e-4).sqrt()).mean()+
     F.relu(1-(zp.var(0,unbiased=False)+1e-4).sqrt()).mean())/2
center=z-z.mean(0); cov=center.T@center/(len(z)-1)
off=cov.square().sum()-cov.diag().square().sum()
loss=25*inv+25*var+off/z.shape[1]; loss.backward()
assert torch.isfinite(z.grad).all(); print(inv.item(),var.item(),off.item())
