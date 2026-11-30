import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
idx=[1,3,4];grid=torch.zeros(6,6,dtype=torch.long)
for a,b in zip(idx,idx[1:]):grid[a,b]=1
grid[idx[-1],idx[0]]=2
path=[1]
while path[-1]!=4:
 nxt=torch.where(grid[path[-1]]==1)[0];assert len(nxt)==1;path.append(int(nxt[0]))
assert path==idx and grid[path[-1],path[0]]==2
print('discontinuous entity word indices:',path)
