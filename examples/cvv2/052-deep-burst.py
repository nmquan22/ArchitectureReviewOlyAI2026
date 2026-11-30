import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
s=torch.ones(1,1,8,8);sig=torch.tensor([.02,.03,.4])[:,None,None,None]
frames=s+sig*torch.randn(3,1,8,8);w=(1/sig.square());w=w/w.sum(0,keepdim=True)
fused=(w*frames).sum(0)
assert torch.allclose(w.sum(0),torch.ones_like(w.sum(0)))
print('uniform/weighted MSE:',((frames.mean(0)-s[0])**2).mean().item(),((fused-s[0])**2).mean().item())
