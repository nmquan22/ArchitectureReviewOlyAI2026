import torch
from torchvision.ops import batched_nms
# Hai tile nhìn thấy cùng vật; chuyển về tọa độ toàn ảnh trước merge.
local = torch.tensor([[40.,20.,70.,60.],[8.,20.,38.,60.]])
offsets = torch.tensor([[0.,0.,0.,0.],[32.,0.,32.,0.]])
boxes = local + offsets
scores = torch.tensor([.9,.8]); labels=torch.tensor([1,1])
keep = batched_nms(boxes,scores,labels,.5)
assert len(keep)==1
print('global boxes',boxes.tolist(),'kept',keep.tolist())
