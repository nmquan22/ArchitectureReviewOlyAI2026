import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
l,d=7,16;h=torch.randn(l,d);i,j=torch.triu_indices(l,l)
pair=nn.Linear(2*d,24)(torch.cat([h[i],h[j]],-1))
assert len(i)==l*(l+1)//2
lookup={(int(a),int(b)):k for k,(a,b) in enumerate(zip(i,j))}
assert (2,5) in lookup and (5,2) not in lookup
print('handshaking sequence:',tuple(pair.shape),'span index',lookup[2,5])
