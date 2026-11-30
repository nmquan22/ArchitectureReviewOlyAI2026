import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.rand(30,3);cent=x[[0,8,17]];dist=torch.cdist(cent,x)
mask=dist<.5;rel=x[None]-cent[:,None]
f=nn.Linear(3,16)(rel).masked_fill(~mask[:,:,None],-torch.inf).max(1).values
assert f.shape==(3,16) and torch.isfinite(f).all()
print('neighbors per centroid:',mask.sum(1).tolist())
