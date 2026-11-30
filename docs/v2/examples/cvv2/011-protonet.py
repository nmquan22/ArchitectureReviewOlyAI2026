import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
support=torch.randn(4,3,16,requires_grad=True); query=torch.randn(6,16)
proto=support.mean(1); logits=-torch.cdist(query,proto).square()
y=torch.tensor([0,1,2,3,0,2]); loss=F.cross_entropy(logits,y)
loss.backward(); assert logits.shape==(6,4)
assert torch.allclose(support[:,[2,0,1]].mean(1),proto)
print('episode logits',logits.shape)
