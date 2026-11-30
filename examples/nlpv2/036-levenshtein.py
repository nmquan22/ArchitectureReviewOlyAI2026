import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
y=['<bos>','I','very','like','cats','<eos>'];delete=[False,False,True,False,False,False]
y=[a for a,d in zip(y,delete) if not d];out=[]
for j,a in enumerate(y):
 out.append(a)
 if j==1:out.append('<mask>')
assert out==['<bos>','I','<mask>','like','cats','<eos>']
print('edited draft:',out)
