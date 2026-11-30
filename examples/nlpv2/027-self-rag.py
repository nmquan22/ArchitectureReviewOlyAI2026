import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
logp=torch.tensor([-1.2,-1.0,-1.5]);rel=torch.tensor([.9,.3,.95]);sup=torch.tensor([.8,.1,.99]);util=torch.tensor([.7,.9,.8])
score=logp+.5*rel.log()+sup.log()+.2*util.log()
best=int(score.argmax());assert best!=1
print('selected supported branch:',best)
