import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(8,24);enc=nn.Sequential(nn.Linear(24,24),nn.Dropout(.2));a=F.normalize(enc(x),dim=-1);b=F.normalize(enc(x),dim=-1)
loss=F.cross_entropy(a@b.T/.1,torch.arange(8));loss.backward()
assert not torch.equal(a,b)
print('dropout contrastive loss:',loss.item())
