import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
a=F.normalize(torch.randn(7,16),dim=-1); b=a[[2,0,6,1,4,3,5]]
s=a@b.T/0.08
p=s.softmax(1)*s.softmax(0)
j=p.argmax(1); mutual=p.argmax(0)[j]==torch.arange(7)
assert mutual.all() and j.unique().numel()==7
print('coarse mutual matches:',list(enumerate(j.tolist())))
