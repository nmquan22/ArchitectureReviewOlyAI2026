import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
q=F.normalize(torch.randn(3,16),dim=-1);d=F.normalize(torch.randn(2,7,16),dim=-1)
s=torch.einsum('qc,dlc->dql',q,d);valid=torch.tensor([[1]*7,[1]*4+[0]*3]).bool()
s=s.masked_fill(~valid[:,None,:],-torch.inf);score=s.max(-1).values.sum(-1)
assert score.shape==(2,)
print('late interaction scores:',score.tolist())
