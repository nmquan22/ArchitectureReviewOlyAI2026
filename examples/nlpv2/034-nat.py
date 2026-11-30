import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
h=torch.randn(4,16);fertility=torch.tensor([1,0,2,1]);expanded=torch.repeat_interleave(h,fertility,dim=0)
assert expanded.shape==(4,16) and torch.equal(expanded[1],expanded[2])
print('source fertility / target length:',fertility.tolist(),len(expanded))
