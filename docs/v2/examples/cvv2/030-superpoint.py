import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
logits=torch.randn(1,65,3,4)
p=logits.softmax(1)[:,:64]
heat=F.pixel_shuffle(p,8)
assert heat.shape==(1,1,24,32)
assert torch.allclose(p.sum(1),1-logits.softmax(1)[:,64])
print('heatmap:',tuple(heat.shape),'max',heat.max().item())
