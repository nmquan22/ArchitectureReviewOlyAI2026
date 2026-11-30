import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
from torchvision.models.optical_flow import raft_small
model=raft_small(weights=None,progress=False).eval()
x=torch.rand(1,3,128,128)*2-1
with torch.no_grad(): flows=model(x,x,num_flow_updates=2)
assert len(flows)==2 and flows[-1].shape==(1,2,128,128)
print('iterations / flow shape:',len(flows),tuple(flows[-1].shape))
