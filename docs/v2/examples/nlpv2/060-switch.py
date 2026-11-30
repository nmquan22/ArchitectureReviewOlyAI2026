import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(20,16);router=nn.Linear(16,4);p=router(x).softmax(-1);idx=p.argmax(-1);f=F.one_hot(idx,4).float().mean(0).detach();P=p.mean(0)
aux=4*(f*P).sum();aux.backward()
assert router.weight.grad is not None
print('expert loads / balance loss:',f.tolist(),aux.item())
