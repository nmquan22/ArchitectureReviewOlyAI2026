import torch
from torchvision.ops import box_iou, batched_nms
boxes=torch.tensor([[0.,0.,10.,10.],[1.,1.,11.,11.],[1.,1.,11.,11.]])
scores=torch.tensor([.9,.8,.7]); classes=torch.tensor([1,1,2])
iou=box_iou(boxes,boxes)
keep=batched_nms(boxes,scores,classes,.5)
assert keep.tolist()==[0,2]
assert torch.allclose(iou.diag(),torch.ones(3))
print('IoU',iou.tolist(),'class-aware keep',keep.tolist())
