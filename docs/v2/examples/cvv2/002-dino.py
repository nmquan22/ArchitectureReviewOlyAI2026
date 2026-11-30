import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
student=nn.Linear(16,7); teacher=nn.Linear(16,7)
teacher.load_state_dict(student.state_dict()); teacher.requires_grad_(False)
center=torch.zeros(1,7); x=torch.randn(8,16)
s=student(x+.1*torch.randn_like(x))
with torch.no_grad():
    t=teacher(x); target=((t-center)/.07).softmax(-1)
loss=-(target*F.log_softmax(s/.1,-1)).sum(-1).mean(); loss.backward()
with torch.no_grad(): center.mul_(.9).add_(t.mean(0,keepdim=True),alpha=.1)
assert student.weight.grad is not None and teacher.weight.grad is None
print('entropy',-(target*target.clamp_min(1e-9).log()).sum(-1).mean().item())
