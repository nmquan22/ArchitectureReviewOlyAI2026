import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
f=F.normalize(torch.randn(4,5,16),dim=-1);q=f[2,3]
p=(torch.einsum('hwc,c->hw',f,q)/.03).flatten().softmax(0)
y,x=torch.meshgrid(torch.arange(4.),torch.arange(5.),indexing='ij')
xy=torch.stack([(p*x.flatten()).sum(),(p*y.flatten()).sum()])
assert torch.allclose(xy,torch.tensor([3.,2.]),atol=.1)
print('query localization:',xy.tolist())
