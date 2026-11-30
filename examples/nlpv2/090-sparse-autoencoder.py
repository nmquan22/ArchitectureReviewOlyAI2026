import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(32,16);enc=nn.Linear(16,64);dec=nn.Linear(64,16,bias=False)
with torch.no_grad():dec.weight.copy_(F.normalize(dec.weight,dim=0))
z=F.relu(enc(x));hat=dec(z);loss=F.mse_loss(hat,x)+.01*z.abs().mean();loss.backward()
assert z.shape==(32,64)
print('SAEactivefraction/reconstruction:',float((z>0).float().mean()),F.mse_loss(hat,x).item())
