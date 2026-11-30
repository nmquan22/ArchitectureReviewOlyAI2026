import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
b,k,l,d=2,3,6,24;x=torch.randn(b,k,l,d)
enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,4,48,batch_first=True,dropout=0),1)
h=enc(x.reshape(b*k,l,d)).reshape(b,k*l,d)
dec=nn.TransformerDecoder(nn.TransformerDecoderLayer(d,4,48,batch_first=True,dropout=0),1)
y=dec(torch.randn(b,4,d),h)
assert y.shape==(b,4,d)
print('FiD encoder memory:',tuple(h.shape))
