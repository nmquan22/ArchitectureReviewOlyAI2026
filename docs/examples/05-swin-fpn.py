import torch
from collections import OrderedDict
from torchvision.ops import FeaturePyramidNetwork
features = OrderedDict(c2=torch.randn(2,32,32,32),
    c3=torch.randn(2,64,16,16),c4=torch.randn(2,128,8,8))
neck = FeaturePyramidNetwork([32,64,128],64)
out = neck(features)
assert out['c2'].shape == (2,64,32,32)
print({k:tuple(v.shape) for k,v in out.items()})
