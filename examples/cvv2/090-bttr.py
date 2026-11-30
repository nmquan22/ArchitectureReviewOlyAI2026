import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
y=['\frac','{','a','+','b','}','{','c','}'];rev=list(reversed(y));assert list(reversed(rev))==y
balance=0
for tok in y:
 balance += (tok=='{')-(tok=='}')
 assert balance>=0
assert balance==0
print('R2L training tokens:',rev)
