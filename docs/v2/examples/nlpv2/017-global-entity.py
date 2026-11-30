import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
u=torch.tensor([[1.1,1.0],[1.2,1.]])
compat=torch.tensor([[0.,0.],[0.,1.0]])
score=u[0,:,None]+u[1,None,:]+compat
flat=score.argmax();best=(int(flat//2),int(flat%2))
assert best==(1,1)
print('global entity choices:',best)
