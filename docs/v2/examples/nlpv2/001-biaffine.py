import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
s=torch.tensor([[-1e9,5.,1.],[5.,-1e9,1.],[2.,1.,-1e9]])
heads=s.argmax(-1)
assert heads[0]==1 and heads[1]==0
h=torch.randn(3,8); U=nn.Parameter(torch.randn(8,8)*.1)
biaffine=h@U@h.T
loss=F.cross_entropy(biaffine,torch.tensor([1,2,0]));loss.backward()
print('local cycle 0↔1',heads.tolist(),'biaffine shape',biaffine.shape)
