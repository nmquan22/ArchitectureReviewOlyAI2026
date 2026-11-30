import torch
from torch import nn
h=torch.randn(2,8,32)
a_head,o_head=nn.Linear(32,3),nn.Linear(32,3)
a,o=a_head(h),o_head(h)
ya=torch.tensor([[0,1,2,0,0,0,0,0],[0,0,1,0,0,0,0,0]])
yo=torch.tensor([[0,0,0,0,1,0,0,0],[0,0,0,0,0,1,2,0]])
loss=nn.functional.cross_entropy(a.flatten(0,1),ya.flatten())
loss+=nn.functional.cross_entropy(o.flatten(0,1),yo.flatten())
loss.backward(); assert a.shape==o.shape==(2,8,3)
print(float(loss.detach()))
