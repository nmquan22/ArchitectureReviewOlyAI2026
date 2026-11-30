import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
score=torch.tensor([.9,.8,.7,.6,.5]);correct=torch.tensor([1.,0.,1.,1.,0.]);order=score.argsort(descending=True);risk=(1-correct[order]).cumsum(0)/torch.arange(1,6);coverage=torch.arange(1,6)/5
assert risk.shape==coverage.shape
print('risk/coverage:',list(zip(risk.tolist(),coverage.tolist())))
