import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
u=torch.tensor([.2,-.4]);c=torch.tensor([.5,.1])
def guide(s):return u+s*(c-u)
assert torch.allclose(guide(0),u) and torch.allclose(guide(1),c)
print('guided noise s=5:',guide(5).tolist())
