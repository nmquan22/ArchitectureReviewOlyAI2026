import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
E=torch.randn(10,8);a=3;grad=torch.randn(8);delta=(E-E[a])@grad;delta[a]=-torch.inf;b=int(delta.argmax())
assert b!=a
actual=(E[b]@grad)-(E[a]@grad)
assert torch.allclose(actual,delta[b])
print('highestfirst-orderreplacement:',a,b,float(actual))
