import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
H=torch.tensor([[1.,0.,0.],[0.,1.,0.]]);y=torch.tensor([.4,.8]);x=torch.linalg.pinv(H)@y
x2=x+torch.tensor([0.,0.,3.])
assert torch.allclose(H@x,y) and torch.allclose(H@x2,y)
print('same measurements, different nullspace:',x.tolist(),x2.tolist())
