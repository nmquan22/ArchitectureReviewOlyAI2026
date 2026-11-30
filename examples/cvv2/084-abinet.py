import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
logit=torch.randn(2,6,20,requires_grad=True);emb=nn.Embedding(20,16);soft=logit.softmax(-1).detach()@emb.weight
q=torch.randn(2,6,16);att=nn.MultiheadAttention(16,4,batch_first=True);mask=torch.eye(6,dtype=torch.bool)
y,w=att(q,soft,soft,attn_mask=mask);y.square().mean().backward()
assert logit.grad is None and emb.weight.grad is not None
assert w.diagonal(dim1=-2,dim2=-1).abs().max()<1e-7
print('cloze diagonal blocked; vision gradient detached')
