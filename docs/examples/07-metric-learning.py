import torch
from torch import nn
import torch.nn.functional as F
project = nn.Linear(16,8)
a = F.normalize(project(torch.randn(3,16)),dim=-1)
p = F.normalize(project(torch.randn(3,16)),dim=-1)
n = F.normalize(project(torch.randn(3,16)),dim=-1)
loss = nn.TripletMarginLoss(margin=.3)(a,p,n)
loss.backward()
rank = (a @ p.T).argsort(descending=True,dim=-1)
assert rank.shape == (3,3)
print(rank.tolist(),float(loss.detach()))
