import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(2,4,32);z=torch.fft.rfft(x);weight=nn.Parameter(torch.randn(4,6,5,dtype=torch.cfloat)*.1);out=torch.zeros(2,6,17,dtype=torch.cfloat)
out[:,:,:5]=torch.einsum('bik,iok->bok',z[:,:,:5],weight);y=torch.fft.irfft(out,n=32)+nn.Conv1d(4,6,1)(x)
y.square().mean().backward();assert weight.grad is not None
print('Fourier operator layer:',tuple(y.shape))
