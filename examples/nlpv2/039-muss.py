import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
emb=nn.Embedding(50,16);control=nn.Embedding(8,16);tokens=torch.tensor([[2,9,8,4]])
ids=torch.tensor([[1,5]]);x=torch.cat([control(ids),emb(tokens)],1)
assert x.shape==(1,6,16)
print('control-prefix tokens:',tuple(x.shape))
