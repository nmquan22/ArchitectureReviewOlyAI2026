import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
f=torch.randn(2,36,16);att=nn.Linear(16,4)(f).transpose(1,2).softmax(-1);tokens=att@f
assert tokens.shape==(2,4,16) and torch.allclose(att.sum(-1),torch.ones(2,4))
print('pixels→semantic tokens:',f.shape[1],tokens.shape[1])
