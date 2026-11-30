import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
a=torch.randn(3,3);q,_=torch.linalg.qr(a);scale=torch.exp(torch.tensor([-.5,.2,.7]));cov=q@torch.diag(scale.square())@q.T
eig=torch.linalg.eigvalsh(cov)
assert (eig>0).all() and torch.allclose(cov,cov.T,atol=1e-6)
print('Gaussian covariance eigenvalues:',eig.tolist())
