import torch
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation
cfg=SegformerConfig(num_labels=3,depths=[1,1,1,1],
    hidden_sizes=[16,32,64,128],num_attention_heads=[1,2,4,8],
    decoder_hidden_size=32)
m=SegformerForSemanticSegmentation(cfg)
x=torch.randn(2,3,64,64); y=torch.randint(0,3,(2,64,64))
z=m(pixel_values=x).logits
z=F.interpolate(z,size=(64,64),mode='bilinear',align_corners=False)
loss=F.cross_entropy(z,y); loss.backward()
assert z.shape==(2,3,64,64)
print(tuple(z.shape),float(loss.detach()))
