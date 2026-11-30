import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
normal=torch.tensor([1,1,2,2]);bad=torch.tensor([1,1,1,2]);vocab=normal.unique();local_ok=torch.isin(bad,vocab).all();hist=lambda x:torch.bincount(x,minlength=3)
assert local_ok and not torch.equal(hist(normal),hist(bad))
print('local vocabulary normal; global composition violated:',hist(bad).tolist())
