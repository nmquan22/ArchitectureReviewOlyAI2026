import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
entities=F.normalize(torch.randn(100,24),dim=-1);gold=torch.tensor([7,31,88]);mentions=entities[gold]+.01*torch.randn(3,24)
scores=mentions@entities.T;ids=scores.topk(5,dim=-1).indices
recall=(ids==gold[:,None]).any(1).float().mean()
assert recall==1
print('candidate recall@5:',recall.item())
