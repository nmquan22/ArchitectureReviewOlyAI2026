import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
edge_logits=torch.randn(4,4,requires_grad=True)
gold=torch.zeros(4,4);gold[2,0]=1;gold[2,1]=1
valid=~torch.eye(4,dtype=torch.bool)
edge_loss=F.binary_cross_entropy_with_logits(edge_logits[valid],gold[valid])
labels=torch.randn(4,4,3,requires_grad=True)
label_loss=F.cross_entropy(labels[gold.bool()],torch.tensor([1,2]))
(edge_loss+label_loss).backward()
assert gold[2].sum()==2
print('multi-head dependent',gold[2].tolist())
