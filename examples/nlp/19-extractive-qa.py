import torch
from torch import nn
h=torch.randn(2,8,32); logits=nn.Linear(32,2)(h)
s,e=logits.unbind(-1)
valid=torch.tensor([[0,0,0,1,1,1,1,0],[0,0,0,1,1,1,1,0]],dtype=torch.bool)
s=s.masked_fill(~valid,-1e9); e=e.masked_fill(~valid,-1e9)
score=s[:,:,None]+e[:,None,:]
i,j=torch.arange(8)[:,None],torch.arange(8)[None,:]
score=score.masked_fill((j<i)|(j-i>=4),-1e9)
idx=score.flatten(1).argmax(-1); start,end=idx//8,idx%8
assert (end>=start).all()
loss=nn.functional.cross_entropy(s,torch.tensor([3,4]))+nn.functional.cross_entropy(e,torch.tensor([4,6]))
loss.backward(); print(list(zip(start.tolist(),end.tolist())))
