import torch
from torch import nn
q=torch.randn(2,32); entities=torch.randn(2,4,32)
valid=torch.tensor([[1,1,1,0],[1,1,0,0]],dtype=torch.bool)
q=q[:,None].expand(-1,4,-1)
feat=torch.cat([q,entities,q*entities,(q-entities).abs()],-1)
score=nn.Sequential(nn.Linear(128,32),nn.ReLU(),nn.Linear(32,1))(feat).squeeze(-1)
score=score.masked_fill(~valid,-1e9)
loss=nn.functional.cross_entropy(score,torch.tensor([2,0])); loss.backward()
assert valid.gather(1,score.argmax(-1,keepdim=True)).all()
print(score.argmax(-1).tolist(),float(loss.detach()))
