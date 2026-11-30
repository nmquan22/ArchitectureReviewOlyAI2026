import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(12,8);dist=torch.cdist(x,x);dist.fill_diagonal_(torch.inf);idx=dist.topk(3,largest=False).indices
center=x[:,None].expand(-1,3,-1);edge=torch.cat([center,x[idx]-center],-1)
y=nn.Sequential(nn.Linear(16,24),nn.ReLU())(edge).max(1).values
assert y.shape==(12,24) and not (idx==torch.arange(12)[:,None]).any()
print('dynamic graph features:',tuple(y.shape))
