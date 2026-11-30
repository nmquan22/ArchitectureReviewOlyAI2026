import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(1,12,8,8);q,k,v=nn.Conv2d(12,36,1)(x).chunk(3,1)
q=F.normalize(q.flatten(2),dim=-1);k=F.normalize(k.flatten(2),dim=-1);v=v.flatten(2)
a=(q@k.transpose(-1,-2)).softmax(-1);y=(a@v).reshape_as(x)
assert a.shape==(1,12,12) and y.shape==x.shape
print('channel attention:',tuple(a.shape))
