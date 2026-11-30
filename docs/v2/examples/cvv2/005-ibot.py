import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
s=torch.randn(2,6,9,requires_grad=True)
t=torch.randn(2,6,9).softmax(-1).detach()
mask=torch.tensor([[1,0,1,0,0,1],[0,1,0,1,0,0]],dtype=torch.bool)
per=-(t*F.log_softmax(s,-1)).sum(-1)
loss=per[mask].mean(); loss.backward()
assert s.grad[~mask].abs().sum()==0
print('supervised patches',mask.sum().item(),loss.item())
