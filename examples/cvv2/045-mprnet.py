import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
r=torch.tensor([0.,1e-4,.1],requires_grad=True);eps=1e-3
loss=torch.sqrt(r*r+eps*eps).sum();loss.backward()
assert r.grad[0]==0 and 0<r.grad[1]<1
print('Charbonnier gradients:',r.grad.tolist())
