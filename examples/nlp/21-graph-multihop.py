import torch
from torch import nn
h=torch.randn(3,16)
# source→target edges, relation0/1 khác nhau.
src=torch.tensor([0,1,2]); dst=torch.tensor([1,2,1]); rel=torch.tensor([0,0,1])
weights=nn.Parameter(torch.randn(2,16,16)*.1)
self_map=nn.Linear(16,16)
messages=torch.einsum('ed,edh->eh',h[src],weights[rel])
agg=torch.zeros_like(h).index_add(0,dst,messages)
out=torch.relu(self_map(h)+agg)
loss=out.square().mean(); loss.backward()
assert out.shape==(3,16)
print(tuple(out.shape),float(loss.detach()))
