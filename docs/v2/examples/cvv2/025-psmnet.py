import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
d=torch.arange(12.)
cost=(d-4.3).square().requires_grad_()
p=(-cost/0.5).softmax(0); pred=(p*d).sum()
loss=(pred-4.4).square();loss.backward()
assert cost.grad.abs().sum()>0
print('disparity / entropy:',pred.item(),-(p*p.clamp_min(1e-8).log()).sum().item())
