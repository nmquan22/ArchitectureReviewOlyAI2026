import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
from torchvision.transforms.functional import gaussian_blur
x=torch.rand(1,3,64,64);blur=gaussian_blur(x,[5,5],[1.1,1.1])
lr=F.interpolate(blur,scale_factor=.25,mode='bicubic',align_corners=False)
lr=(lr+.03*torch.randn_like(lr)).clamp(0,1)
assert lr.shape==(1,3,16,16)
print('synthetic LR range:',lr.min().item(),lr.max().item())
