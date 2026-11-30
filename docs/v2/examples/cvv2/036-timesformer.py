import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
t,n,c=8,16,32
full=(t*n)**2;fact=n*t*t+t*n*n
x=torch.randn(n,t,c);a=nn.MultiheadAttention(c,4,batch_first=True)
y=a(x,x,x,need_weights=False)[0]
assert y.shape==(n,t,c)
print('attention entries full/divided:',full,fact,'ratio',full/fact)
