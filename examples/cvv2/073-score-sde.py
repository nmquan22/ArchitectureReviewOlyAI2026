import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.tensor([1.,-2.,.5]);var=torch.tensor(2.);score=-x/var;f=-.5*x;g2=torch.tensor(1.)
reverse=f-g2*score;ode=f-.5*g2*score
assert not torch.allclose(reverse,ode)
print('reverse SDE / probability-flow drift:',reverse.tolist(),ode.tolist())
