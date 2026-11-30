import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
model=nn.Sequential(nn.Linear(8,16),nn.ReLU(),nn.Linear(16,4));x=torch.randn(1,8);clean=model[1](model[0](x)).detach();base=model(x)
hook=model[1].register_forward_hook(lambda m,inp,out:clean)
restored=model(x+torch.randn_like(x));hook.remove()
assert torch.allclose(base,restored)
print('activationpatchrestoredoutput:',tuple(restored.shape))
