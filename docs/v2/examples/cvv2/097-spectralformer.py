import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
spectrum=torch.randn(5,40);groups=spectrum.unfold(-1,5,1);tokens=nn.Linear(5,16)(groups)
assert tokens.shape==(5,36,16)
print('spectral group tokens:',tuple(tokens.shape))
