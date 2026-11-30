import torch
from torchvision.models.detection import fcos_resnet50_fpn
m = fcos_resnet50_fpn(weights=None,weights_backbone=None,
    num_classes=3,min_size=64,max_size=96,score_thresh=.1).eval()
with torch.inference_mode():
    out = m([torch.rand(3,64,64)])[0]
assert out['boxes'].shape[-1] == 4
print(type(m).__name__,{k:tuple(v.shape) for k,v in out.items()})
