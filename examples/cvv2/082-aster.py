import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
img=torch.rand(1,1,12,32);yy,xx=torch.meshgrid(torch.linspace(-1,1,12),torch.linspace(-1,1,32),indexing='ij')
grid=torch.stack([xx,yy],-1)[None].requires_grad_();out=F.grid_sample(img,grid,align_corners=True)
assert torch.allclose(out,img,atol=2e-6)
out.square().mean().backward();assert grid.grad.abs().sum()>0
print('rectification-grid gradient norm:',grid.grad.norm().item())
