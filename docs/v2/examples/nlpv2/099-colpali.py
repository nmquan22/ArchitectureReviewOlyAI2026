import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
q=F.normalize(torch.randn(4,16),dim=-1);page=F.normalize(torch.randn(3,20,16),dim=-1);sim=torch.einsum('qd,pnd->pqn',q,page);score=sim.max(-1).values.sum(-1)
assert score.shape==(3,)
print('visualpage lateinteractionranking:',score.argsort(descending=True).tolist())
