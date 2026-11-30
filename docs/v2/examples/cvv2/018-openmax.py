import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
d=torch.tensor([.1,.5,1.,2.,4.])
shape,scale=2.,1.5
cdf=1-torch.exp(-(d/scale).pow(shape))
retained=1-cdf
assert (retained[1:]<=retained[:-1]).all()
print('tail-based retained mass',retained.tolist())
