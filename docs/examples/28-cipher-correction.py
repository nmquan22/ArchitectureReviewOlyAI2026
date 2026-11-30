import torch
from torch import nn
# Demo aligned substitution task, không phải solution một challenge cụ thể.
V=27; enc=nn.Embedding(V,32)
ctx=nn.TransformerEncoder(nn.TransformerEncoderLayer(32,4,64,
    dropout=0.,batch_first=True),1)
head=nn.Linear(32,V); pos=nn.Embedding(32,32)
x=torch.randint(1,V,(2,12)); y=(x-1+5)%(V-1)+1
h=ctx(enc(x)+pos(torch.arange(12))[None])
z=head(h)
loss=nn.functional.cross_entropy(z.flatten(0,1),y.flatten()); loss.backward()
assert z.shape==(2,12,V)
print(float(loss.detach()))
