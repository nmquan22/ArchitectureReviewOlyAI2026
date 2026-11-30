import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=['The','very','big','cat'];pointer=[0,2,3];draft=[x[i] for i in pointer];draft.insert(2,'<mask>')
assert draft==['The','big','<mask>','cat']
assert len(set(pointer))==len(pointer)
print('reordered insertion draft:',draft)
