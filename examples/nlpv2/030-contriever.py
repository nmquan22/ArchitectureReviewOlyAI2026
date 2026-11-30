import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
online=nn.Linear(16,16,bias=False);target=nn.Linear(16,16,bias=False);target.load_state_dict(online.state_dict())
x=torch.randn(4,16);q=F.normalize(online(x),dim=-1)
with torch.no_grad():k=F.normalize(target(x+.02*torch.randn_like(x)),dim=-1)
queue=F.normalize(torch.randn(20,16),dim=-1);logits=torch.cat([(q*k).sum(-1,keepdim=True),q@queue.T],1)/.1
loss=F.cross_entropy(logits,torch.zeros(4,dtype=torch.long));loss.backward()
with torch.no_grad():
 for a,b in zip(target.parameters(),online.parameters()):a.mul_(.99).add_(b,alpha=.01)
assert target.weight.grad is None
print('contrastive loss:',loss.item())
