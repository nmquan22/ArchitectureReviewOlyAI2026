import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
nums=torch.tensor([12.,7.,20.,-2.]);greater=nums[:,None]>nums[None,:];h=torch.randn(4,16)
msg=greater.float()@nn.Linear(16,16)(h);out=nn.GRUCell(16,16)(msg,h)
assert not greater.diag().any() and greater[2,0]
print('numeric ordering graph:',greater.int().tolist(),'features',tuple(out.shape))
