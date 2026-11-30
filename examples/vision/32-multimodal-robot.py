import torch
from torch import nn
cell=nn.Embedding(20,32); pos=nn.Embedding(64,32)
word=nn.Embedding(100,32); robot=nn.Embedding(6,8)
read=nn.MultiheadAttention(32,4,batch_first=True)
head=nn.Linear(40,6)
grid=cell(torch.randint(0,20,(2,64)))+pos(torch.arange(64))[None]
instruction=word(torch.randint(1,100,(2,10)))
query=instruction.mean(1,keepdim=True)
state,_=read(query,grid,grid,need_weights=False)
z=head(torch.cat([state[:,0],robot(torch.tensor([0,5]))],-1))
loss=nn.functional.cross_entropy(z,torch.tensor([2,4])); loss.backward()
assert z.shape==(2,6)
print(tuple(z.shape),float(loss.detach()))
