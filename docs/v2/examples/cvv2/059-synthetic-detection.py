import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(16,16);z=torch.fft.fft2(x);shift=torch.roll(x,3,0)
a=z.abs();b=torch.fft.fft2(shift).abs()
assert torch.allclose(a,b,atol=1e-4)
print('shift changes image, preserves spectrum magnitude:',float((x-shift).abs().mean()))
