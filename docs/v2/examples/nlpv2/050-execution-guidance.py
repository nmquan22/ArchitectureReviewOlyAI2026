import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
def execute_div(a,b):
 if b==0:return {'valid':False,'error':'division by zero'}
 return {'valid':True,'value':a/b}
beam=[(2,0),(0,3),(6,2)];kept=[(a,b) for a,b in beam if execute_div(a,b)['valid']]
assert (0,3) in kept and (2,0) not in kept
print('execution-valid candidates:',kept)
