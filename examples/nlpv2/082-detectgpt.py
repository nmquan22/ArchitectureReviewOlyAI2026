import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
original=torch.tensor([-1.3,-2.1]);perturbed=torch.tensor([[-1.8,-1.7,-1.9],[-2.,-2.2,-2.05]])
d=(original-perturbed.mean(1))/perturbed.std(1).clamp_min(1e-6)
assert d[0]>d[1]
print('normalizedcurvatureproxy:',d.tolist())
