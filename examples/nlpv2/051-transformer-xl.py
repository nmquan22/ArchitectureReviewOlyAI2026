import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
m,l,d=5,4,16;mem=torch.randn(1,m,d).detach();cur=torch.randn(1,l,d);kv=torch.cat([mem,cur],1)
mask=torch.arange(m+l)[None,:]>m+torch.arange(l)[:,None]
a=nn.MultiheadAttention(d,4,batch_first=True);out,w=a(cur,kv,kv,attn_mask=mask)
assert w[0,0,m+1:].abs().sum()==0 and out.shape==cur.shape
print('memory/current attention shape:',tuple(w.shape))
