import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
l,d=9,8;q=torch.randn(l,d);k=torch.randn(l,d);v=torch.randn(l,5);gamma=.9
idx=torch.arange(l);D=torch.where(idx[:,None]>=idx[None,:],gamma**(idx[:,None]-idx[None,:]),0.)
parallel=((q@k.T)*D)@v;S=torch.zeros(d,5);ys=[]
for t in range(l):S=gamma*S+torch.outer(k[t],v[t]);ys.append(q[t]@S)
recurrent=torch.stack(ys);assert torch.allclose(parallel,recurrent,atol=3e-6)
print('retention duality error:',(parallel-recurrent).abs().max().item())
