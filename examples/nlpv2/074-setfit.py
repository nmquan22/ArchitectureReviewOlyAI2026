import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(6,16);y=torch.tensor([0,0,0,1,1,1]);i,j=torch.triu_indices(6,6,offset=1);target=(y[i]==y[j]).float();enc=nn.Linear(16,16)
h=F.normalize(enc(x),dim=-1);sim=(h[i]*h[j]).sum(-1);loss=F.mse_loss(sim,target*2-1);loss.backward()
assert len(target)==15
print('positive/negative contrastive pairs:',int(target.sum()),len(target)-int(target.sum()))
