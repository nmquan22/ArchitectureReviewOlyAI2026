import torch
from torch import nn
h=torch.randn(2,8,16)
a=h[:,1:3].mean(1); b=h[:,5:7].mean(1)
pair=torch.cat([a,b,a*b,(a-b).abs()],-1)
head=nn.Sequential(nn.Linear(64,32),nn.ReLU(),nn.Linear(32,4))
z=head(pair)
loss=nn.functional.cross_entropy(z,torch.tensor([1,3])); loss.backward()
assert z.shape==(2,4)
print(tuple(pair.shape),float(loss.detach()))
