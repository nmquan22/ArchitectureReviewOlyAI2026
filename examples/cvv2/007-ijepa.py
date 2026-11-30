import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
context=torch.randn(2,5,24,requires_grad=True)
queries=nn.Embedding(16,24)(torch.tensor([8,9,10]))[None].expand(2,-1,-1)
read=nn.MultiheadAttention(24,4,batch_first=True)
pred,_=read(queries,context,context,need_weights=False)
target=torch.randn_like(pred).detach()
loss=F.l1_loss(pred,target); loss.backward()
assert context.grad.abs().sum()>0
print('predicted target block',pred.shape)
