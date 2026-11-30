import copy, torch
from torch import nn
import torch.nn.functional as F
online=nn.Sequential(nn.Linear(16,32),nn.ReLU(),nn.Linear(32,8))
target=copy.deepcopy(online).requires_grad_(False)
predictor=nn.Linear(8,8); opt=torch.optim.AdamW(
    list(online.parameters())+list(predictor.parameters()),lr=1e-3)
x=torch.randn(4,16); v1=x+.1*torch.randn_like(x); v2=x+.1*torch.randn_like(x)
q=F.normalize(predictor(online(v1)),dim=-1)
with torch.no_grad(): t=F.normalize(target(v2),dim=-1)
loss=2-2*(q*t).sum(-1).mean(); loss.backward(); opt.step()
with torch.no_grad():
    for p,t in zip(online.parameters(),target.parameters()): t.mul_(.99).add_(p,alpha=.01)
assert all(p.grad is None for p in target.parameters())
print(float(loss.detach()))
