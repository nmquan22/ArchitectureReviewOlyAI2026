import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.linspace(0,1,101);a=torch.tensor(.8);y=x.clone()
for _ in range(8):y=y+a*y*(1-y)
assert y.min()>=0 and y.max()<=1 and (y[1:]>=y[:-1]).all()
print('enhanced middle gray:',y[50].item())
