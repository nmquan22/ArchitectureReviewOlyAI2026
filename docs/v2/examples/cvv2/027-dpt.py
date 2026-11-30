import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
h=torch.randn(2,16,32)
readout=nn.Linear(32,24);f=readout(h).transpose(1,2).reshape(2,24,4,4)
head=nn.Sequential(nn.Conv2d(24,16,3,padding=1),nn.GELU(),nn.Conv2d(16,1,1))
y=head(F.interpolate(f,scale_factor=4,mode='bilinear',align_corners=False))
assert y.shape==(2,1,16,16)
print('dense prediction:',tuple(y.shape))
