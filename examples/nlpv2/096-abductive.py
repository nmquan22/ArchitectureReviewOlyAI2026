import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
prior=torch.tensor([.7,.3]);likelihood=torch.tensor([.1,.9]);posterior=prior*likelihood;posterior/=posterior.sum()
assert posterior.argmax()==1
print('prior/posterior explanation ranking:',prior.tolist(),posterior.tolist())
