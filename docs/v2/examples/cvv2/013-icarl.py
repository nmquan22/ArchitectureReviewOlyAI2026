import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=F.normalize(torch.randn(20,8),dim=-1); mu=x.mean(0)
chosen=[]; total=torch.zeros(8)
for k in range(4):
    errors=((total[None]+x)/(k+1)-mu).square().sum(-1)
    if chosen: errors[chosen]=float('inf')
    idx=int(errors.argmin()); chosen.append(idx); total+=x[idx]
assert len(set(chosen))==4
print('mean approximation error',(x[chosen].mean(0)-mu).norm().item())
