import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.arange(5.).view(1,1,1,5).expand(1,1,3,5)
yy,xx=torch.meshgrid(torch.linspace(-1,1,3),torch.linspace(-1,1,5),indexing='ij')
grid=torch.stack((xx+2/4,yy),-1)[None]
y=F.grid_sample(x,grid,align_corners=True,padding_mode='border')
assert torch.allclose(y[0,0,1],torch.tensor([1.,2.,3.,4.,4.]))
print('sample x+1:',y[0,0,1].tolist())
