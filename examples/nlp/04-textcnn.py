import torch
from torch import nn
emb=nn.Embedding(100,32)
convs=nn.ModuleList([nn.Conv1d(32,16,k) for k in (2,3,4)])
head=nn.Linear(48,3)
ids=torch.randint(1,100,(2,12)) # không padding trong demo
h=emb(ids).transpose(1,2)
f=torch.cat([torch.relu(c(h)).amax(-1) for c in convs],dim=-1)
z=head(f); loss=nn.functional.cross_entropy(z,torch.tensor([0,2]))
loss.backward(); assert f.shape==(2,48)
print(tuple(z.shape),float(loss.detach()))
