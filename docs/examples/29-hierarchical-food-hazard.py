import torch
from torch import nn
feat=torch.randn(4,32)
parent=nn.Linear(32,2)(feat); child=nn.Linear(32,4)(feat)
child_to_parent=torch.tensor([0,0,1,1])
yc=torch.tensor([0,1,2,3]); yp=child_to_parent[yc]
loss=nn.functional.cross_entropy(parent,yp)+nn.functional.cross_entropy(child,yc)
# Valid hierarchy decoding: score parent and child jointly.
joint=child.log_softmax(-1)+parent.log_softmax(-1)[:,child_to_parent]
choice=joint.argmax(-1); loss.backward()
assert choice.shape==(4,)
print('child',choice.tolist(),'parent',child_to_parent[choice].tolist())
