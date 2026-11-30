import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
beta=torch.linspace(.0001,.02,100);abar=(1-beta).cumprod(0);x0=torch.randn(3,4);eps=torch.randn_like(x0);t=torch.tensor([1,30,90]);a=abar[t,None]
xt=a.sqrt()*x0+(1-a).sqrt()*eps;recovered=(xt-(1-a).sqrt()*eps)/a.sqrt()
assert torch.allclose(recovered,x0,atol=1e-6)
print('oracle x0 reconstruction error:',(recovered-x0).abs().max().item())
