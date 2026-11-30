import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.zeros(1,1,16,16);x[:,:,8,8]=1
z=torch.fft.rfft2(x);fy=torch.fft.fftfreq(16)[:,None];fx=torch.fft.rfftfreq(16)[None,:]
filt=torch.exp(-30*(fy*fy+fx*fx));y=torch.fft.irfft2(z*filt,s=(16,16))
assert y.shape==x.shape and y[0,0,7,8]>0
print('global spectral response sum:',y.sum().item())
