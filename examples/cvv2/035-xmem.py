import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
k=F.normalize(torch.randn(8,16),dim=-1);q=k[[2,6]];v=F.one_hot(torch.arange(8)%3,3).float()
a=(q@k.T/.05).softmax(-1);r=a@v
assert torch.allclose(a.sum(-1),torch.ones(2))
assert r.argmax(-1).tolist()==[2,0]
print('retrieved object labels:',r.argmax(-1).tolist())
