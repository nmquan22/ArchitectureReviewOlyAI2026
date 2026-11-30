import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
i=F.normalize(torch.randn(4,32),dim=-1);text=F.normalize(torch.randn(2,32),dim=-1)
p=(i@text.T/.07).softmax(-1)[:,0]
assert ((p>=0)&(p<=1)).all()
print('positive prompt probabilities:',p.tolist())
