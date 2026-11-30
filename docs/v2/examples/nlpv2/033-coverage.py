import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
energy=torch.tensor([2.,2.,1.]);coverage=torch.tensor([1.5,0.,0.])
before=energy.softmax(0);after=(energy-2*coverage).softmax(0)
assert after[0]<before[0] and after[1]>before[1]
print('attention before/after coverage:',before.tolist(),after.tolist())
