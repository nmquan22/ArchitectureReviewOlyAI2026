import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
chosen=torch.tensor([-4.,-7.],requires_grad=True);rejected=torch.tensor([-6.,-5.],requires_grad=True);ref_c=torch.tensor([-5.,-6.]);ref_r=torch.tensor([-5.5,-5.5]);margin=.2*((chosen-ref_c)-(rejected-ref_r))
loss=-F.logsigmoid(margin).mean();loss.backward()
assert (chosen.grad<0).all() and (rejected.grad>0).all()
print('DPO loss:',loss.item())
