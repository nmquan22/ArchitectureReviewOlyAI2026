import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
A=torch.tensor([.8,.95]);B=torch.tensor([1.,.5]);C=torch.tensor([.4,.7]);u=torch.randn(10);h=torch.zeros(2);ys=[]
for x in u:h=A*h+B*x;ys.append((C*h).sum())
K=torch.stack([(C*A**k*B).sum() for k in range(10)]);conv=torch.stack([(K[:t+1]*u[:t+1].flip(0)).sum() for t in range(10)])
assert torch.allclose(torch.stack(ys),conv,atol=1e-6)
print('SSM recurrent/convolution max error:',(torch.stack(ys)-conv).abs().max().item())
