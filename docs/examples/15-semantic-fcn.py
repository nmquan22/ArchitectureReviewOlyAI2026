import torch
from torch import nn
import torch.nn.functional as F
m=nn.Sequential(nn.Conv2d(3,32,3,stride=2,padding=1),nn.ReLU(),
    nn.Conv2d(32,3,1))
x=torch.randn(2,3,64,64)
y=torch.randint(0,3,(2,64,64)); y[:,0,:]=255
z=F.interpolate(m(x),size=y.shape[-2:],mode='bilinear',align_corners=False)
loss=F.cross_entropy(z,y,ignore_index=255)
loss.backward()
assert z.argmax(1).shape==y.shape
print(tuple(z.shape),float(loss.detach()))
