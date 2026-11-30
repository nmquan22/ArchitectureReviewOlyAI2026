import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
a=torch.randn(2,8,requires_grad=True); b=torch.randn(2,8,requires_grad=True)
sa=torch.tensor([[1.],[4.]]); sb=torch.tensor([[3.],[2.]])
merged=(sa*a+sb*b)/(sa+sb)
assert torch.allclose(merged*(sa+sb),sa*a+sb*b,atol=1e-6)
loss=merged.square().mean(); loss.backward()
print('token masses',(sa+sb).flatten().tolist())
