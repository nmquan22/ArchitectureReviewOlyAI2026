import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
n=5; span=torch.randn(n,n+1)
chart={}; back={}
for i in range(n): chart[i,i+1]=span[i,i+1]
for width in range(2,n+1):
    for i in range(n-width+1):
        j=i+width; candidates=[(chart[i,k]+chart[k,j],k) for k in range(i+1,j)]
        best,k=max(candidates,key=lambda v:float(v[0]));chart[i,j]=span[i,j]+best;back[i,j]=k
assert (0,n) in chart
print('best root split',back[0,n],'tree score',chart[0,n].item())
