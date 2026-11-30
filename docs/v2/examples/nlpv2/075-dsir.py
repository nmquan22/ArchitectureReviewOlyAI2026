import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
p=torch.tensor([.7,.2,.1]);q=torch.tensor([.2,.3,.5]);counts=torch.tensor([[8.,1.,1.],[1.,3.,6.],[3.,4.,3.]])
logw=counts@(q.log()-p.log());weights=logw.softmax(0)
assert int(weights.argmax())==1
print('importance-resampling weights:',weights.tolist())
