import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
raw=torch.arange(64.).reshape(1,1,8,8)
packed=torch.cat([raw[:,:,0::2,0::2],raw[:,:,0::2,1::2],raw[:,:,1::2,0::2],raw[:,:,1::2,1::2]],1)
out=torch.empty_like(raw)
for k,(a,b) in enumerate([(0,0),(0,1),(1,0),(1,1)]):out[:,:,a::2,b::2]=packed[:,k:k+1]
assert torch.equal(raw,out)
print('RGGB packed:',tuple(packed.shape))
