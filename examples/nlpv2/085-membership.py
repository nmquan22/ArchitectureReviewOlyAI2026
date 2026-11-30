import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
a=torch.tensor([-1.,-1.1,-.9,-1.2,-1.]);b=torch.tensor([-.5,-.6,-.4,-.5,-5.]);k=2
sa=a.topk(k,largest=False).values.mean();sb=b.topk(k,largest=False).values.mean()
assert a.mean()<b.mean() or sb<sa
print('mean/tailscores:',a.mean().item(),b.mean().item(),sa.item(),sb.item())
