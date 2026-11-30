import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn
m=maskrcnn_resnet50_fpn(weights=None,weights_backbone=None,
    num_classes=2,min_size=64,max_size=96,
    rpn_pre_nms_top_n_test=30,rpn_post_nms_top_n_test=10,
    box_detections_per_img=5,box_score_thresh=0.).eval()
with torch.inference_mode():
    out=m([torch.rand(3,64,64)])[0]
assert out['masks'].shape[1:]==(1,64,64)
print({k:tuple(v.shape) for k,v in out.items()})
