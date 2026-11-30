import torch
from torch import nn
ids=torch.tensor([[2,3,4,0],[5,6,0,0]])
mask=ids.ne(0)
emb=nn.Embedding(20,16,padding_idx=0); head=nn.Linear(16,3)
h=emb(ids)
pooled=(h*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
z=head(pooled)
loss=nn.functional.cross_entropy(z,torch.tensor([0,2])); loss.backward()
assert emb.weight.grad[0].abs().sum()==0
print(tuple(pooled.shape),float(loss.detach()))
