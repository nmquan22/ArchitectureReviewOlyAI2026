import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(12);A=-torch.exp(torch.tensor(-.2));delta=F.softplus(x);abar=torch.exp(delta*A);bbar=torch.expm1(delta*A)/A
h=torch.tensor(0.);ys=[]
for t in range(len(x)):h=abar[t]*h+bbar[t]*x[t];ys.append(h)
assert ((abar>0)&(abar<1)).all() and torch.isfinite(torch.stack(ys)).all()
print('selective decay range:',abar.min().item(),abar.max().item())
