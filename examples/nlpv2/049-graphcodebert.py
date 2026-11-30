import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
n,d=7,16;x=torch.randn(1,n,d);allowed=torch.eye(n,dtype=torch.bool);allowed[:4,:4]=True
for a,b in [(4,1),(5,2),(6,3),(4,5),(5,6)]:allowed[a,b]=allowed[b,a]=True
att=nn.MultiheadAttention(d,4,batch_first=True);y,w=att(x,x,x,attn_mask=~allowed)
assert w[0][~allowed].abs().max()<1e-7
print('graph attention allowed edges:',int(allowed.sum()))
