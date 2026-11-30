import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(30,3);a=torch.randn(3,3);r,_=torch.linalg.qr(a);y=2*x@r+torch.tensor([1.,2.,3.])
xc=x-x.mean(0);yc=y-y.mean(0);u,s,vh=torch.linalg.svd(xc.T@yc);rr=u@vh
scale=s.sum()/xc.square().sum();pred=scale*xc@rr+y.mean(0)
assert torch.allclose(pred,y,atol=2e-5)
print('pointmap alignment scale:',scale.item())
