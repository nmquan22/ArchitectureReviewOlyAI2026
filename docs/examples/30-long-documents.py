import torch
from torch import nn
chunks=torch.randn(2,5,32)
valid=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],dtype=torch.bool)
attn=nn.Linear(32,1)(chunks).squeeze(-1).masked_fill(~valid,-1e9)
a=attn.softmax(-1)
doc=(chunks*a[...,None]).sum(1)
z=nn.Linear(32,3)(doc)
loss=nn.functional.cross_entropy(z,torch.tensor([0,2])); loss.backward()
assert torch.allclose(a[0,3:],torch.zeros(2))
print(tuple(doc.shape),float(loss.detach()))
