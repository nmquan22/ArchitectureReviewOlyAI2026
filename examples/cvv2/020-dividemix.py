import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
observed=F.one_hot(torch.tensor([0,1,2,0]),3).float()
p=torch.randn(4,3).softmax(-1).detach(); clean=torch.tensor([.9,.6,.2,.1])[:,None]
ref=clean*observed+(1-clean)*p
sharp=ref.pow(2); sharp=sharp/sharp.sum(-1,keepdim=True)
assert torch.allclose(sharp.sum(-1),torch.ones(4))
print('refined targets',sharp.tolist())
