import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
k=torch.randn(8)*.2;v=torch.randn(8);decay=.8;num=torch.tensor(0.);den=torch.tensor(0.)
for t in range(8):num=decay*num+k[t].exp()*v[t];den=decay*den+k[t].exp()
w=decay**torch.arange(7,-1,-1)*k.exp();explicit=(w*v).sum()/w.sum()
assert torch.allclose(num/den,explicit,atol=1e-6)
print('recurrent normalized WKV:',float(num/den))
