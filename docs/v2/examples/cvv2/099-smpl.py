import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
v=torch.tensor([[0.,0.,0.,1.],[1.,0.,0.,1.]])
T=torch.eye(4).repeat(2,1,1);T[1,1,3]=1
w=torch.tensor([[1.,0.],[.25,.75]]);trans=torch.einsum('jkl,vl->vjk',T,v);out=(w[:,:,None]*trans).sum(1)
assert torch.allclose(out[:,3],torch.ones(2)) and torch.allclose(out[1,:3],torch.tensor([1.,.75,0.]))
print('toy skinned vertices:',out[:,:3].tolist())
