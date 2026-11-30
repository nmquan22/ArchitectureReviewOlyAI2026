import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
pv=torch.tensor([.2,.3,.5,0.,0.]);ids=torch.tensor([1,4,1]);att=torch.tensor([.2,.5,.3]);pc=torch.zeros(5).scatter_add_(0,ids,att)
p=.4*pv+.6*pc
assert torch.allclose(p.sum(),torch.tensor(1.)) and torch.allclose(pc[1],torch.tensor(.5))
print('extended vocab distribution:',p.tolist())
