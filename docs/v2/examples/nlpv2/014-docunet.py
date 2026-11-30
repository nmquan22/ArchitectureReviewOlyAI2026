import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
e=torch.randn(1,5,16)
a=e[:,:,None,:].expand(-1,-1,5,-1);b=e[:,None,:,:].expand(-1,5,-1,-1)
x=torch.cat([a,b,a*b],-1).permute(0,3,1,2)
y=nn.Sequential(nn.Conv2d(48,24,3,padding=1),nn.ReLU(),nn.Conv2d(24,4,1))(x)
valid=~torch.eye(5,dtype=torch.bool)
assert y[:,:,valid].shape==(1,4,20)
print('entity-pair relation map:',tuple(y.shape))
