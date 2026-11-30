import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
leaf=F.normalize(torch.randn(6,16),dim=-1);parent=F.normalize(torch.stack([leaf[:3].mean(0),leaf[3:].mean(0)]),dim=-1)
allnodes=torch.cat([leaf,parent]);q=parent[0]
ids=(allnodes@q).topk(3).indices.tolist();lineage={6:[0,1,2],7:[3,4,5]}
sources=sorted(set(j for i in ids for j in lineage.get(i,[i])))
assert all(0<=i<6 for i in sources)
print('retrieved nodes / source leaves:',ids,sources)
