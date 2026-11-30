import torch
import torch.nn.functional as F
student=torch.nn.Linear(8,3)
with torch.no_grad():
    probs=torch.randn(6,3).softmax(-1)
    conf,pseudo=probs.max(-1); keep=conf>.6
logits=student(torch.randn(6,8))
per=F.cross_entropy(logits,pseudo,reduction='none')
loss=(per*keep).sum()/keep.sum().clamp_min(1)
loss.backward()
assert torch.isfinite(loss)
print('coverage',keep.float().mean().item(),'loss',float(loss.detach()))
