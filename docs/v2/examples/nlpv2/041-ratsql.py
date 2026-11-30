import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
n,d=6,16;x=torch.randn(n,d);rel=torch.randint(0,5,(n,n));rk=nn.Embedding(5,d);rv=nn.Embedding(5,d)
q,k,v=nn.Linear(d,d)(x),nn.Linear(d,d)(x),nn.Linear(d,d)(x)
a=torch.einsum('id,ijd->ij',q,k[None]+rk(rel))/d**.5;a=a.softmax(-1)
y=(a[:,:,None]*(v[None]+rv(rel))).sum(1)
assert y.shape==(n,d)
print('relation-aware schema features:',tuple(y.shape))
