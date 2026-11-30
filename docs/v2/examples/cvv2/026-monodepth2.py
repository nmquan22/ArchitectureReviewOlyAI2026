import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
reproj=torch.tensor([[.1,.8,.3,.9],[.7,.2,.4,.8]],requires_grad=True)
identity=torch.tensor([[.5,.5,.2,.7],[.6,.6,.3,.9]])
r=reproj.min(0).values; baseline=identity.min(0).values
keep=r<baseline;loss=r[keep].mean();loss.backward()
assert keep.tolist()==[True,True,False,False]
print('valid geometry pixels:',keep.tolist())
