import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
stack=[];buffer=list(range(4));actions=[]
while buffer:stack.append(buffer.pop(0));actions.append('SHIFT')
while len(stack)>1:
    right=stack.pop();left=stack.pop();stack.append((left,right));actions.append('REDUCE')
assert len(stack)==1 and len(actions)==7
print('binary discourse skeleton',stack[0])
