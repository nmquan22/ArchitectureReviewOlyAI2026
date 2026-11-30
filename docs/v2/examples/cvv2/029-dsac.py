import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
s=torch.tensor([1.,0.,-1.],requires_grad=True);err=torch.tensor([.2,1.,4.])
p=s.softmax(0);loss=(p*err).sum();loss.backward()
expected=p.detach()*(err-loss.detach())
assert torch.allclose(s.grad,expected)
print('score gradients:',s.grad.tolist())
