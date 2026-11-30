import torch
from torch import nn
import torch.nn.functional as F
pair=torch.randn(4,32)
entity=nn.Linear(32,3)(pair); attr=nn.Linear(32,3)(pair)
# Chỉ 4 category hợp lệ: (entity, attribute).
valid=torch.tensor([[0,0],[0,2],[1,1],[2,0]])
score=entity[:,valid[:,0]]+attr[:,valid[:,1]]
va=1+8*nn.Linear(32,2)(pair).sigmoid()
loss=F.cross_entropy(score,torch.tensor([0,1,2,3]))
loss+=.1*F.mse_loss(va,torch.tensor([[7.,6.],[3.,8.],[5.,5.],[8.,4.]]))
loss.backward(); chosen=valid[score.argmax(-1)]
assert chosen.shape==(4,2)
print('valid category pairs',chosen.tolist())
