import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
order=torch.tensor([2,0,3,1]);rank=torch.empty_like(order);rank[order]=torch.arange(4)
visible=rank[None,:]<rank[:,None]
assert not visible.diag().any() and int(visible.sum())==6
assert visible[0,2] and not visible[2,0]
print('allowed target-content attention by query row:',visible.int().tolist())
