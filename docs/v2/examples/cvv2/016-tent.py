import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
norm=nn.BatchNorm1d(8,affine=True,track_running_stats=False)
head=nn.Linear(8,3).requires_grad_(False)
x=torch.randn(12,8)
p=head(norm(x)).softmax(-1)
loss=-(p*p.clamp_min(1e-9).log()).sum(-1).mean(); loss.backward()
assert norm.weight.grad is not None and head.weight.grad is None
print('entropy',loss.item())
