import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
z=torch.randn(4,7,12,requires_grad=True);w=torch.log1p(F.relu(z)).sum(1)
flops=w.mean(0).square().sum();flops.backward()
assert w.shape==(4,12) and (w>=0).all()
print('vocabulary activation / sparsity loss:',tuple(w.shape),flops.item())
