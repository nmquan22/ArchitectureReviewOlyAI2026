import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
scores=torch.randn(8,4)
Q=torch.exp(scores/.3).T; Q=Q/Q.sum()
for _ in range(20):
    Q=Q/Q.sum(1,keepdim=True)/Q.shape[0]
    Q=Q/Q.sum(0,keepdim=True)/Q.shape[1]
assignment=(Q*8).T
assert torch.allclose(assignment.sum(1),torch.ones(8),atol=1e-3)
print('cluster masses',assignment.sum(0).tolist())
