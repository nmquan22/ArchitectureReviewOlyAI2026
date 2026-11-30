import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
B,N,D=2,16,8
x=torch.randn(B,N,D)
order=torch.rand(B,N).argsort(1); restore=order.argsort(1)
keep=order[:,:4]
visible=x.gather(1,keep[...,None].expand(-1,-1,D))
padded=torch.cat([visible,torch.zeros(B,N-4,D)],1)
restored=padded.gather(1,restore[...,None].expand(-1,-1,D))
mask=torch.ones(B,N); mask.scatter_(1,keep,0)
assert torch.allclose(restored[mask==0],x[mask==0])
head=nn.Linear(D,D); pred=head(restored)
loss=((pred-x).square().mean(-1)*mask).sum()/mask.sum()
loss.backward(); print('visible',visible.shape,'masked loss',loss.item())
