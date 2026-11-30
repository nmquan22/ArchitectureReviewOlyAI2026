import torch
from torch import nn
h=torch.randn(2,7,32)
mask=torch.tensor([[0,1,1,0,0,0,0],[0,0,0,0,1,0,0]],dtype=torch.float)
aspect=(h*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
query=nn.Linear(32,32)(aspect)[:,None]
context,_=nn.MultiheadAttention(32,4,batch_first=True)(query,h,h)
z=nn.Linear(64,3)(torch.cat([aspect,context[:,0]],-1))
loss=nn.functional.cross_entropy(z,torch.tensor([2,0])); loss.backward()
assert z.shape==(2,3)
print(float(loss.detach()))
