import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
from scipy.optimize import linear_sum_assignment
cost=torch.tensor([[.1,.9],[.85,.12]])
scores=torch.tensor([.92,.23]);hi=torch.where(scores>.6)[0];lo=torch.where((scores>.1)&(scores<=.6))[0]
r,c=linear_sum_assignment(cost[:,hi].numpy());pairs=[(int(i),int(hi[j])) for i,j in zip(r,c)]
left=[i for i in range(2) if i not in [a for a,b in pairs]]
r,c=linear_sum_assignment(cost[left][:,lo].numpy());pairs += [(left[i],int(lo[j])) for i,j in zip(r,c)]
assert sorted(pairs)==[(0,0),(1,1)]
print('recovered association:',pairs)
