import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
value=torch.tensor([2.,5.,8.]);logit=torch.tensor([2.,-1.,1.],requires_grad=True);p=logit.sigmoid()
s=(p*value).sum();count=p.sum();avg=s/count.clamp_min(1e-6)
(s-10).square().backward();assert logit.grad is not None
print('soft SUM/COUNT/AVG:',s.item(),count.item(),avg.item())
