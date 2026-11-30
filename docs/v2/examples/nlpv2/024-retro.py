import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
chunk=torch.randn(2,8,32);neighbors=torch.randn(2,3,12,32)
mem=neighbors.flatten(1,2);cross=nn.MultiheadAttention(32,4,batch_first=True)
y,w=cross(chunk,mem,mem)
assert y.shape==chunk.shape and w.shape==(2,8,36)
print('chunk-to-neighbor attention:',tuple(w.shape))
