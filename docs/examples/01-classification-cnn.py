import torch
from torch import nn
torch.manual_seed(42)
m = nn.Sequential(nn.Conv2d(3,32,3,padding=1), nn.ReLU(),
    nn.MaxPool2d(2), nn.Conv2d(32,64,3,padding=1), nn.ReLU(),
    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64,4))
x, y = torch.randn(2,3,64,64), torch.tensor([0,3])
logits = m(x)
loss = nn.CrossEntropyLoss()(logits,y)
loss.backward()
assert logits.shape == (2,4) and torch.isfinite(loss)
print('logits', tuple(logits.shape), 'loss', loss.item())
