import torch
from torch import nn
enc=nn.GRU(16,32,batch_first=True,bidirectional=True)
emb=nn.Embedding(40,16); dec=nn.GRU(16+64,32,batch_first=True)
query=nn.Linear(32,64); head=nn.Linear(32+64,40)
source=torch.tensor([[3,4,5,0],[6,7,8,9]])
memory,_=enc(emb(source)); state=torch.zeros(1,2,32)
scores=torch.einsum('bd,bsd->bs',query(state[0]),memory)
a=scores.masked_fill(source.eq(0),-1e9).softmax(-1)
ctx=torch.einsum('bs,bsd->bd',a,memory)
out,state=dec(torch.cat([emb(torch.tensor([1,1])),ctx],-1)[:,None],state)
z=head(torch.cat([out[:,0],ctx],-1))
loss=nn.functional.cross_entropy(z,torch.tensor([10,11])); loss.backward()
print(tuple(z.shape),float(loss.detach()))
