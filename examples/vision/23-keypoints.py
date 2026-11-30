import torch
from torch import nn
head=nn.Conv2d(32,3,1)
z=head(torch.randn(2,32,16,16))
target=torch.zeros_like(z); target[:,:,8,5]=1
visible=torch.tensor([[1.,1.,0.],[1.,0.,1.]])
per=(z-target).square().mean((-2,-1))
loss=(per*visible).sum()/visible.sum().clamp_min(1)
loss.backward()
index=z.flatten(2).argmax(-1)
xy=torch.stack([index%16,index//16],dim=-1)
assert xy.shape==(2,3,2)
print(xy.tolist(),float(loss.detach()))
