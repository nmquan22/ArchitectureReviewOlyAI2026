import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(50,8);mu=x.mean(0);center=x-mu;cov=center.T@center/(len(x)-1)+.01*torch.eye(8);L=torch.linalg.cholesky(cov)
q=torch.randn(4,8)-mu;white=torch.linalg.solve_triangular(L,q.T,upper=False);dist=white.square().sum(0).sqrt()
assert torch.isfinite(dist).all()
print('Mahalanobis distances:',dist.tolist())
