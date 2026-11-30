import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(1,8,6,6);illum=torch.sigmoid(torch.randn(1,8,6,6))
q,k,v=nn.Conv2d(8,24,1)(x).chunk(3,1)
q=F.normalize(q.flatten(2),dim=-1);k=F.normalize(k.flatten(2),dim=-1)
a=(q@k.transpose(1,2)).softmax(-1)
y=(a@(v*illum).flatten(2)).reshape_as(x)
assert y.shape==x.shape
print('illumination-guided features:',tuple(y.shape))
