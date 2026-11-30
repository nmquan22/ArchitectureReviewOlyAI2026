import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(1,1,12,12);mask=torch.rand_like(x)<.15
inp=x.masked_fill(mask,0);model=nn.Conv2d(1,1,3,padding=1)
pred=model(inp);loss=(pred[mask]-x[mask]).square().mean();loss.backward()
assert torch.equal(inp[mask],torch.zeros_like(inp[mask]))
print('supervised masked pixels:',int(mask.sum()),'loss',loss.item())
