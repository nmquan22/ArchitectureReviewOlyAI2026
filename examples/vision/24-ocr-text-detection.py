import torch
from torch import nn
import torch.nn.functional as F
head=nn.Conv2d(32,2,1)
z=head(torch.randn(2,32,32,32))
p=z[:,:1].sigmoid(); t=z[:,1:].sigmoid()
soft_binary=torch.sigmoid(20*(p-t))
y=torch.zeros_like(p); y[:,:,10:20,3:28]=1
loss=F.binary_cross_entropy_with_logits(z[:,:1],y)
loss=loss+F.binary_cross_entropy(soft_binary.clamp(1e-6,1-1e-6),y)
loss.backward()
assert soft_binary.shape==(2,1,32,32)
print(float(loss.detach()))
