import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(2,8,12,6);b,h,w,c=x.shape;m=4
win=x.reshape(b,h//m,m,w//m,m,c).permute(0,1,3,2,4,5).reshape(-1,m*m,c)
y=win.reshape(b,h//m,w//m,m,m,c).permute(0,1,3,2,4,5).reshape_as(x)
assert torch.equal(x,y)
print('window tokens:',tuple(win.shape))
