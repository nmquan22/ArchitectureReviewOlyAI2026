import torch
from torch import nn
h=torch.randn(2,6,16)
a=nn.Linear(16,12)(h); o=nn.Linear(16,12)(h)
W=nn.Parameter(torch.randn(4,12,12)*.02)
z=torch.einsum('bid,rde,bje->bijr',a,W,o)
y=torch.zeros(2,6,6,dtype=torch.long); y[:,1,4]=2
loss=nn.functional.cross_entropy(z.reshape(-1,4),y.flatten())
loss.backward(); assert z.shape==(2,6,6,4)
print(tuple(z.shape),float(loss.detach()))
