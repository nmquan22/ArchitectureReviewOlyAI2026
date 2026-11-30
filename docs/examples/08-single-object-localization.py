import torch
from torch import nn
from torchvision.ops import generalized_box_iou_loss
feat = torch.randn(2,16)
cls, box = nn.Linear(16,3), nn.Linear(16,4)
raw = box(feat).sigmoid().reshape(2,2,2)
lo = raw.min(dim=1).values
hi = raw.max(dim=1).values
pred = torch.cat([lo,hi],dim=-1)
gt = torch.tensor([[.1,.2,.7,.8],[.2,.1,.8,.9]])
loss = nn.functional.cross_entropy(cls(feat),torch.tensor([0,2]))
loss = loss + generalized_box_iou_loss(pred,gt,reduction='mean')
loss.backward()
assert (pred[:,2:] >= pred[:,:2]).all()
print(pred.detach().tolist(),float(loss.detach()))
