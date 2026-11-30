import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
full=torch.tensor([.9,.8]);removed=torch.tensor([.3,.75]);only=torch.tensor([.85,.4]);comp=full-removed;suff=full-only
assert comp[0]>comp[1] and suff[0]<suff[1]
print('comprehensiveness (higher) / sufficiencydrop (lower):',comp.tolist(),suff.tolist())
