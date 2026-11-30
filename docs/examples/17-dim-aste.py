import torch
from torch import nn
import torch.nn.functional as F
pair=torch.randn(6,48)
exists=nn.Linear(48,1)(pair).squeeze(-1)
va=1+8*nn.Linear(48,2)(pair).sigmoid()
ylink=torch.tensor([1.,0.,0.,1.,0.,1.])
yva=torch.tensor([[7.,6.],[5.,5.],[5.,5.],[2.,8.],[5.,5.],[6.,4.]])
mask=ylink.bool(); per=(va-yva).square().mean(-1)
reg=(per*mask).sum()/mask.sum().clamp_min(1)
loss=F.binary_cross_entropy_with_logits(exists,ylink)+.1*reg
loss.backward(); assert va.shape==(6,2)
print(float(loss.detach()),'positive pairs',int(mask.sum()))
