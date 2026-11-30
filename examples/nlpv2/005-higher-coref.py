import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
g=torch.randn(5,16); pair=torch.randn(5,5)
mask=torch.triu(torch.ones(5,5,dtype=torch.bool),diagonal=0)
# Dummy column bảo đảm mention đầu tiên không có softmax toàn masked.
z=torch.cat([torch.zeros(5,1),pair.masked_fill(mask,-1e9)],1)
p=z.softmax(-1); values=torch.cat([torch.zeros(1,16),g],0)
a=p@values; gate=nn.Linear(32,16)(torch.cat([g,a],-1)).sigmoid()
ref=gate*g+(1-gate)*a
assert torch.isfinite(ref).all();print(ref.shape)
