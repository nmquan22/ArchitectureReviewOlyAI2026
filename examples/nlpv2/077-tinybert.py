import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
s=torch.randn(2,7,16,requires_grad=True);t=torch.randn(2,7,32);proj=nn.Linear(16,32);mask=torch.tensor([[1]*7,[1]*4+[0]*3]).bool()
error=(proj(s)-t.detach()).square().mean(-1);loss=(error*mask).sum()/mask.sum();loss.backward()
assert s.grad[1,4:].abs().sum()==0
print('masked intermediate distillation loss:',loss.item())
