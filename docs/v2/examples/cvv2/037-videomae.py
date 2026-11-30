import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
t,h,w,c=4,4,4,8;x=torch.randn(2,t,h*w,c)
mask=torch.rand(h*w)<.875
assert mask.sum()>0 and (~mask).sum()>0
visible=x[:,:,~mask];fullmask=mask[None].expand(t,-1)
assert torch.equal(fullmask[0],fullmask[-1])
print('visible/full tokens:',visible.shape[1]*visible.shape[2],t*h*w)
