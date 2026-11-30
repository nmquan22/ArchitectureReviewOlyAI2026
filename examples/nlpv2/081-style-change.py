import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
h=torch.randn(2,8,24);a,b=h[:,:-1],h[:,1:];features=torch.cat([a,b,(a-b).abs()],-1)
lstm=nn.LSTM(72,16,batch_first=True,bidirectional=True);z,_=lstm(features);p=nn.Linear(32,1)(z).squeeze(-1)
assert p.shape==(2,7)
print('document boundary logits:',tuple(p.shape))
