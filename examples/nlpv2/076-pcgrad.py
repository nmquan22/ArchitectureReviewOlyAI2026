import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
a=torch.tensor([1.,-2.,1.]);b=torch.tensor([-1.,1.,0.]);dot=a@b
assert dot<0
projected=a-dot/b.square().sum()*b
assert abs(float(projected@b))<1e-6
print('gradient before/after projection:',a.tolist(),projected.tolist())
