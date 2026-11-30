import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
vocab=['SELECT','FROM','name','users','<eos>'];state='after_select';legal={'after_select':{'name'},'after_column':{'FROM'}}
logits=torch.tensor([3.,2.,1.,4.,0.]);mask=torch.tensor([w in legal[state] for w in vocab]);masked=logits.masked_fill(~mask,-torch.inf)
assert vocab[int(masked.argmax())]=='name'
print('legal next-token distribution:',masked.softmax(0).tolist())
