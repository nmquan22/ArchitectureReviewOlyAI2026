import torch
from torchvision.models.detection import retinanet_resnet50_fpn
from torchvision.ops import sigmoid_focal_loss
# API khởi tạo detector; ví dụ rẻ minh họa chính phép focal loss.
m = retinanet_resnet50_fpn(weights=None,weights_backbone=None,num_classes=3,
    min_size=64,max_size=96)
z = torch.randn(8,3,requires_grad=True)
y = torch.zeros_like(z); y[0,1]=1
loss = sigmoid_focal_loss(z,y,alpha=.25,gamma=2,reduction='mean')
loss.backward()
assert torch.isfinite(z.grad).all()
print(type(m).__name__,float(loss.detach()))
