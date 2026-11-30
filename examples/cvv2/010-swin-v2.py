import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
q=torch.randn(2,4,12); k=torch.randn(2,4,12)
cos=lambda a,b:F.normalize(a,dim=-1)@F.normalize(b,dim=-1).transpose(-1,-2)
assert torch.allclose(cos(q,k),cos(3*q,2*k),atol=1e-6)
pos=torch.arange(4); delta=(pos[:,None]-pos[None,:]).float()
coords=(delta.sign()*torch.log1p(delta.abs()))[...,None]
bias=nn.Sequential(nn.Linear(1,16),nn.ReLU(),nn.Linear(16,1))(coords).squeeze(-1)
attn=(cos(q,k)/.2+bias).softmax(-1)
assert torch.allclose(attn.sum(-1),torch.ones(2,4))
print('attention',attn.shape)
