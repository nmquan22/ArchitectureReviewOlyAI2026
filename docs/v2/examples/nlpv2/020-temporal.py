import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
a=torch.zeros(4,4,dtype=torch.bool);a[0,1]=1;a[1,2]=1
for k in range(4):a=a|(a[:,k,None]&a[k,None,:])
assert a[0,2] and not a.diag().any()
a[2,0]=1
for k in range(4):a=a|(a[:,k,None]&a[k,None,:])
assert a.diag().any()
print('inconsistent before graph detected')
