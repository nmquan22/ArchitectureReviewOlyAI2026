import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
h=torch.randn(2,8,24);span=torch.tensor([[0,0,1,0,0,0,0,0],[0,0,0,1,1,1,0,0]]).bool();pooled=(h*span[:,:,None]).sum(1)/span.sum(1,keepdim=True)
y=nn.Linear(24,1)(pooled).sigmoid();assert y.shape==(2,1)
print('single/multiword complexity prediction:',y.flatten().tolist())
