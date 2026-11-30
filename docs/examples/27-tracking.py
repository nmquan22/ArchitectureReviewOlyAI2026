import torch
from torchvision.ops import box_iou
from scipy.optimize import linear_sum_assignment
tracks=torch.tensor([[0.,0.,10.,10.],[30.,0.,40.,10.]])
dets=torch.tensor([[31.,0.,41.,10.],[1.,0.,11.,10.],[60.,0.,70.,10.]])
iou=box_iou(tracks,dets)
r,c=linear_sum_assignment((1-iou).numpy())
matches=[(int(a),int(b)) for a,b in zip(r,c) if iou[a,b]>.3]
assert matches==[(0,1),(1,0)]
print('track→detection',matches)
