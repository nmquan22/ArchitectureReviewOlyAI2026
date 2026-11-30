import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
table=nn.Embedding(31,4);x=torch.tensor([[.23,.71],[.8,.1]])*8;base=x.floor().long();frac=x-base
out=0
for a,b in [(0,0),(0,1),(1,0),(1,1)]:
 coord=base+torch.tensor([a,b]);idx=(coord[:,0]*17^coord[:,1]*29)%31
 w=(frac[:,0] if a else 1-frac[:,0])*(frac[:,1] if b else 1-frac[:,1]);out=out+w[:,None]*table(idx)
out.sum().backward();assert table.weight.grad is not None
print('hashed encoding:',tuple(out.shape))
