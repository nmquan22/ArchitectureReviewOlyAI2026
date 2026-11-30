import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
logits=torch.randn(7,1,5,requires_grad=True);target=torch.tensor([1,1,2]);loss=nn.CTCLoss(blank=0)(logits.log_softmax(-1),target,torch.tensor([7]),torch.tensor([3]));loss.backward()
path=[1,0,1,2,2,0];collapsed=[];prev=None
for a in path:
 if a!=0 and a!=prev:collapsed.append(a)
 prev=a
assert collapsed==[1,1,2]
print('CTC loss / repeated-char decode:',loss.item(),collapsed)
