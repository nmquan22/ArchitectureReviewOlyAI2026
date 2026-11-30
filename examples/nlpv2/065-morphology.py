import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
char=nn.Embedding(40,16);attr=nn.Embedding(12,16);lemma=torch.tensor([[3,7,9,2]]);features=torch.tensor([1,5,8])
f=attr(features).sum(0);g=attr(features.flip(0)).sum(0)
x=char(lemma)+f
assert torch.allclose(f,g,atol=1e-6) and x.shape==(1,4,16)
print('feature-conditioned lemma:',tuple(x.shape))
