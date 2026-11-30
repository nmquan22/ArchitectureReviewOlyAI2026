import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
eye=nn.Sequential(nn.Flatten(),nn.Linear(3*8*8,16),nn.ReLU());face=nn.Sequential(nn.Flatten(),nn.Linear(3*8*8,16),nn.ReLU())
l=torch.rand(2,3,8,8);r=torch.rand_like(l);f=torch.rand_like(l);grid=torch.rand(2,25)
y=nn.Linear(16*3+25,2)(torch.cat([eye(l),eye(r),face(f),grid],-1))
assert y.shape==(2,2)
print('gaze coordinates:',tuple(y.shape))
