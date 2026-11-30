import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
k=32;theta=torch.arange(k)*2*torch.pi/k;r=torch.full((k,),3.);xy=torch.stack([r*theta.cos(),r*theta.sin()],1)
area=.5*(xy[:,0]*xy.roll(-1,0)[:,1]-xy[:,1]*xy.roll(-1,0)[:,0]).sum().abs()
assert abs(area.item()-torch.pi*9)<.3
print('star polygon area:',area.item())
