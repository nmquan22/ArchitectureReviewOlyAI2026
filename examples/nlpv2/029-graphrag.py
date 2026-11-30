import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
edges=[(0,1),(1,2),(3,4)];parent=list(range(5))
def find(a):
 while parent[a]!=a:a=parent[a]
 return a
for a,b in edges:parent[find(a)]=find(b)
communities={}
for i in range(5):communities.setdefault(find(i),[]).append(i)
assert sorted(map(len,communities.values()))==[2,3]
print('toy communities with node lineage:',communities)
