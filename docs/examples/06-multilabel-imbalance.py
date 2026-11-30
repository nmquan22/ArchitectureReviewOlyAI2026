import torch
from torch import nn
x = torch.randn(4,8)
y = torch.tensor([[1.,0.,1.],[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
pos = y.sum(0)
w = ((len(y)-pos)/pos.clamp_min(1)).clamp(max=5)
head = nn.Linear(8,3)
z = head(x)
loss = nn.BCEWithLogitsLoss(pos_weight=w)(z,y)
loss.backward()
pred = z.sigmoid() >= torch.tensor([.5,.4,.5])
assert pred.shape == y.shape
print('pos_weight',w.tolist(),'loss',float(loss.detach()))
