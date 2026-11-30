import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
g=torch.randn(4,16); adjacency=torch.tensor([[0.,0.,0.,1.],[0.,0.,0.,0.],[0.,0.,0.,0.],[1.,0.,0.,0.]])
msg=adjacency@g; gate=nn.Linear(32,16)(torch.cat([g,msg],-1)).sigmoid()
updated=gate*g+(1-gate)*msg
assert updated.shape==g.shape
(updated.square().mean()).backward(); print('linked mentions',adjacency.nonzero().tolist())
