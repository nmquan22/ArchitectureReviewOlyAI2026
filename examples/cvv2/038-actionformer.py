import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
t=torch.tensor([3.,7.]);dist=F.softplus(torch.tensor([[1.,2.],[3.,1.]]))
pred=torch.stack([t-dist[:,0],t+dist[:,1]],-1);gt=torch.tensor([[1.,5.],[4.,9.]])
inter=(torch.minimum(pred[:,1],gt[:,1])-torch.maximum(pred[:,0],gt[:,0])).clamp_min(0)
union=(pred[:,1]-pred[:,0])+(gt[:,1]-gt[:,0])-inter
iou=inter/union
assert ((iou>=0)&(iou<=1)).all()
print('segments / tIoU:',pred.tolist(),iou.tolist())
