import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(3,2,24);score=nn.Linear(24,1);p=score(x).squeeze(-1).softmax(-1);swapped=score(x.flip(1)).squeeze(-1).softmax(-1)
assert torch.allclose(swapped,p.flip(1))
print('ending-choice probabilities:',p.tolist())
