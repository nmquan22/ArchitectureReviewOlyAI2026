import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
word=nn.Parameter(torch.randn(50,16));topic=nn.Parameter(torch.randn(5,16));beta=(topic@word.T).softmax(-1);theta=torch.randn(3,5).softmax(-1);p=theta@beta
assert torch.allclose(p.sum(1),torch.ones(3),atol=1e-6)
loss=-p[:,[2,8,10]].clamp_min(1e-9).log().mean();loss.backward()
print('document-word distribution:',tuple(p.shape))
