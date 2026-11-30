import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(50,12);q,_=torch.linalg.qr(torch.randn(12,12));y=x@q
u,s,vh=torch.linalg.svd(x.T@y);w=u@vh
assert torch.allclose(x@w,y,atol=1e-5) and torch.allclose(w.T@w,torch.eye(12),atol=2e-6)
print('orthogonal mapping residual:',(x@w-y).norm().item())
