import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
from dataclasses import dataclass
@dataclass
class Num: value:int
@dataclass
class Add: left:object;right:object
def render(t):
 if isinstance(t,Num):return str(t.value)
 if isinstance(t,Add):return '('+render(t.left)+'+'+render(t.right)+')'
 raise TypeError(t)
tree=Add(Num(2),Add(Num(3),Num(4)));assert render(tree)=='(2+(3+4))'
print('grammar-built AST:',render(tree))
