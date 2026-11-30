import torch
from torch import nn
from torchvision.models import resnet18
m = resnet18(weights=None, num_classes=5)
m.conv1 = nn.Conv2d(3,64,3,stride=1,padding=1,bias=False)
m.maxpool = nn.Identity()
x = torch.randn(2,3,32,32)
z = m(x)
loss = nn.CrossEntropyLoss()(z,torch.tensor([1,4]))
loss.backward()
assert z.shape == (2,5)
print(tuple(z.shape), float(loss.detach()))
