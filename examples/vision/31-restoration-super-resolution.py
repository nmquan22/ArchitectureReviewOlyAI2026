import torch
from torch import nn
import torch.nn.functional as F
m=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.ReLU(),
    nn.Conv2d(32,12,3,padding=1),nn.PixelShuffle(2))
low=torch.rand(2,3,16,16); high=torch.rand(2,3,32,32)
pred=F.interpolate(low,scale_factor=2,mode='bicubic',align_corners=False)+m(low)
loss=F.l1_loss(pred,high); loss.backward()
assert pred.shape==high.shape
print(tuple(pred.shape),float(loss.detach()))
