import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
scores=torch.tensor([.9,.8,.2,.1,.95,.85]);group=torch.tensor([0,0,1,1,2,2]);tau=.5
recalls=torch.stack([(scores[group==g]>=tau).float().mean() for g in range(3)])
assert recalls.min()==0 and recalls.mean()>0
print('pergroup/macro/worstTPR:',recalls.tolist(),recalls.mean().item(),recalls.min().item())
