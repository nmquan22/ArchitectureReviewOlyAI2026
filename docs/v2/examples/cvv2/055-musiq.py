import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(2,10,24);scale=nn.Embedding(3,24);ids=torch.tensor([0]*5+[1]*3+[2]*2)
x=x+scale(ids)[None];q=nn.Parameter(torch.randn(2,1,24))
mask=torch.tensor([[False]*10,[False]*7+[True]*3])
a=nn.MultiheadAttention(24,4,batch_first=True)
y,w=a(q,x,x,key_padding_mask=mask)
assert w[1,0,7:].abs().sum()==0
print('quality pooled features:',tuple(y.shape))
