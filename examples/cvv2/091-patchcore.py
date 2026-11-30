import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(100,8);chosen=[0];dist=torch.cdist(x,x[[0]]).squeeze(1)
for _ in range(9):
 j=int(dist.argmax());chosen.append(j);dist=torch.minimum(dist,torch.cdist(x,x[[j]]).squeeze(1))
query=torch.randn(5,8);scores=torch.cdist(query,x[chosen]).min(1).values
assert len(set(chosen))==10
print('coreset coverage radius / scores:',dist.max().item(),scores.tolist())
