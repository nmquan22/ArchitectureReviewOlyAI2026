import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.tensor([0.,0.]);v=torch.tensor([2.,1.]);endpoint=x+v
z=x.clone()
for _ in range(10):z=z+.1*v
assert torch.allclose(z,endpoint,atol=1e-6)
print('straight constant field one/many-step equal:',endpoint.tolist())
