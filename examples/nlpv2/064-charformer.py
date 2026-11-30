import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(2,12,16);cands=[]
for k in [1,3,5]:cands.append(F.avg_pool1d(x.transpose(1,2),k,stride=1,padding=k//2).transpose(1,2))
h=torch.stack(cands,2);score=nn.Linear(16,1)(h).squeeze(-1);w=score.softmax(2);y=(w[:,:,:,None]*h).sum(2);y.square().mean().backward()
assert y.shape==x.shape
print('soft block weights:',w[0,4].tolist())
