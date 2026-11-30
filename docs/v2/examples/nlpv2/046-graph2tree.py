import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
def execute(t):
 if isinstance(t,(int,float)):return float(t)
 op,a,b=t;a,b=execute(a),execute(b)
 if op=='+':return a+b
 if op=='*':return a*b
 if op=='/':
  if b==0:raise ZeroDivisionError()
  return a/b
 raise ValueError(op)
tree=('*',('+',3,5),2);assert execute(tree)==16
print('tree execution:',execute(tree))
