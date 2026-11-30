import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
h=torch.randn(2,9,24);sub=(h[:,2]+h[:,3])/2
head=nn.Linear(24,6);logits=head(h+sub[:,None])
target=torch.zeros_like(logits);target[:,6,2]=1
mask=torch.tensor([[1]*8+[0],[1]*9]).bool()
loss=(F.binary_cross_entropy_with_logits(logits,target,reduction='none')*mask[:,:,None]).sum()/(mask.sum()*6)
loss.backward();assert head.weight.grad is not None
print('object relation logits:',tuple(logits.shape))
