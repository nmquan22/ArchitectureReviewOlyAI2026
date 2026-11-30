import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
import itertools
local=torch.tensor([[2.,1.5],[2.1,1.7]])
options=list(itertools.product(range(2),repeat=2))
def score(y):
 s=sum(float(local[i,a]) for i,a in enumerate(y))
 return s-2.0*int(y[0]==0 and y[1]==0)
best=max(options,key=score)
assert best!=(0,0)
print('local best [0,0]; globally reranked:',best)
