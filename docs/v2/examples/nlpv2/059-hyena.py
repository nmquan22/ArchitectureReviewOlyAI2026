import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
u=torch.randn(12);h=torch.randn(12);gate=torch.sigmoid(torch.randn(12));n=32
conv=torch.fft.irfft(torch.fft.rfft(u,n)*torch.fft.rfft(h,n),n)[:12]
direct=torch.stack([(u[:t+1].flip(0)*h[:t+1]).sum() for t in range(12)])
assert torch.allclose(conv,direct,atol=2e-6)
y=gate*conv;print('gated long convolution shape:',tuple(y.shape))
