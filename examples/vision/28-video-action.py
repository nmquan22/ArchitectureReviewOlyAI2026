import torch
from torch import nn
frame=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),
    nn.AdaptiveAvgPool2d(1),nn.Flatten())
temporal=nn.GRU(16,32,batch_first=True)
head=nn.Linear(32,4)
x=torch.randn(2,5,3,32,32)
f=frame(x.flatten(0,1)).reshape(2,5,16)
_,h=temporal(f); z=head(h[-1])
loss=nn.functional.cross_entropy(z,torch.tensor([0,3])); loss.backward()
assert z.shape==(2,4)
print(tuple(f.shape),float(loss.detach()))
