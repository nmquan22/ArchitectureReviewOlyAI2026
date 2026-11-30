import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
b,t,n,c=1,5,4,16;x=torch.randn(b,t,n,c)
a=nn.MultiheadAttention(c,4,batch_first=True)
y=x.permute(0,2,1,3).reshape(b*n,t,c);y=a(y,y,y,need_weights=False)[0]
y=y.reshape(b,n,t,c).permute(0,2,1,3)
z=y.reshape(b*t,n,c);z=a(z,z,z,need_weights=False)[0].reshape(b,t,n,c)
assert z.shape==x.shape
print('joint trajectory tokens:',tuple(z.shape))
