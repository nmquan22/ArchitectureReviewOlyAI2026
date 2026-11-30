import torch
from torch import nn
import torch.nn.functional as F
encoder=nn.Linear(16,8)
x=torch.randn(5,16)
q=F.normalize(encoder(x),dim=-1)
d=F.normalize(encoder(x+.05*torch.randn_like(x)),dim=-1)
scores=q@d.T/.1
loss=F.cross_entropy(scores,torch.arange(5)); loss.backward()
assert scores.shape==(5,5)
print('toy recall@1',float((scores.argmax(1)==torch.arange(5)).float().mean()))
