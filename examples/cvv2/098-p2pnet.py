import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
from scipy.optimize import linear_sum_assignment
pred=torch.tensor([[1.,1.],[1.1,1.],[5.,5.],[9.,2.]]);gt=torch.tensor([[1.,1.],[5.,5.]])
cost=torch.cdist(pred,gt);i,j=linear_sum_assignment(cost.numpy())
assert len(i)==2 and len(set(i))==2
print('matched predicted points:',i.tolist(),'unmatched are background')
