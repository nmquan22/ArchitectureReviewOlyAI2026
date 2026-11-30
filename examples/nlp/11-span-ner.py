import torch
from torch import nn
h=torch.randn(1,8,16)
spans=[(s,e) for s in range(8) for e in range(s,min(8,s+3))]
features=torch.stack([torch.cat([h[0,s],h[0,e],h[0,s:e+1].mean(0)])
    for s,e in spans])
head=nn.Linear(48,4) # 0=NONE
z=head(features); y=torch.zeros(len(spans),dtype=torch.long)
y[spans.index((1,2))]=2
loss=nn.functional.cross_entropy(z,y); loss.backward()
assert z.shape==(len(spans),4)
print('candidates',len(spans),'loss',float(loss.detach()))
