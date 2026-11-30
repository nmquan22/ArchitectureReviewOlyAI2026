import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=['She','go','school'];tags=['KEEP','REPLACE:goes','APPEND:today'];out=[]
for w,t in zip(x,tags):
 if t=='KEEP':out.append(w)
 elif t.startswith('REPLACE:'):out.append(t.split(':',1)[1])
 elif t.startswith('APPEND:'):out.extend([w,t.split(':',1)[1]])
 elif t!='DELETE':raise ValueError(t)
assert out==['She','goes','school','today']
print('tag edits:',out)
