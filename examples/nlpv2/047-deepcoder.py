import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
ops={'sum':lambda x:sum(x),'max':lambda x:max(x),'len':lambda x:len(x)}
rank=['max','sum','len'];examples=[([1,2,3],6),([4,-1],3)];tried=[]
for name in rank:
 tried.append(name)
 if all(ops[name](x)==y for x,y in examples):found=name;break
assert found=='sum'
print('verified program / candidates tried:',found,tried)
