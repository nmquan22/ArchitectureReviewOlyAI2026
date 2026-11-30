import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
m = fasterrcnn_resnet50_fpn(weights=None,weights_backbone=None,
    num_classes=3,min_size=64,max_size=96,
    rpn_pre_nms_top_n_train=50,rpn_post_nms_top_n_train=20,
    box_batch_size_per_image=16)
x = [torch.rand(3,64,64),torch.rand(3,64,64)]
targets = [dict(boxes=torch.tensor([[8.,8.,40.,48.]]),
    labels=torch.tensor([1])) for _ in x]
m.train()
losses = m(x,targets)
loss = sum(losses.values())
loss.backward()
assert torch.isfinite(loss)
print({k:float(v.detach()) for k,v in losses.items()})
