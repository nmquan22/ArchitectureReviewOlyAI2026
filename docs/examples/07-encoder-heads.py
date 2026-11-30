import torch
from torch import nn
h=torch.randn(2,6,32)
sentence=nn.Linear(32,3)(h.mean(1))
token=nn.Linear(32,5)(h)
reg=nn.Linear(32,2)(h.mean(1))
loss=nn.functional.cross_entropy(sentence,torch.tensor([0,2]))
loss=loss+nn.functional.binary_cross_entropy_with_logits(sentence,
    torch.tensor([[1.,0.,1.],[0.,1.,0.]]))
loss=loss+nn.functional.smooth_l1_loss(reg,torch.tensor([[2.,3.],[4.,5.]]))
loss.backward()
assert token.shape==(2,6,5)
print('sentence',tuple(sentence.shape),'token',tuple(token.shape),'reg',tuple(reg.shape))
