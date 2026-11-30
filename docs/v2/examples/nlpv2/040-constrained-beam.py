import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
phrase=[7,8,9];stream=[1,7,8,3,7,8,9,2];state=0;ok=False
for tok in stream:
 if tok==phrase[state]:state+=1
 else:state=1 if tok==phrase[0] else 0
 if state==len(phrase):ok=True;break
assert ok
print('lexical constraint completed:',phrase)
