import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
pairs=torch.randn(5,32);head=nn.Linear(32,1);scores=head(pairs).squeeze(-1);groups=[slice(0,2),slice(2,5)]
probs=[scores[g].softmax(0) for g in groups]
assert all(torch.allclose(p.sum(),torch.tensor(1.)) for p in probs)
print('sense candidate probabilities:',[p.tolist() for p in probs])
