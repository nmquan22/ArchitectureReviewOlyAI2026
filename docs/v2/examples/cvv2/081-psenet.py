import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
mask=torch.ones(5,9,dtype=torch.bool);labels=torch.zeros(5,9,dtype=torch.long);labels[2,1]=1;labels[2,7]=2
for _ in range(12):
 old=labels.clone()
 for y in range(5):
  for x in range(9):
   if old[y,x] or not mask[y,x]:continue
   near=[int(old[a,b]) for a,b in [(y-1,x),(y+1,x),(y,x-1),(y,x+1)] if 0<=a<5 and 0<=b<9 and old[a,b]>0]
   if near:labels[y,x]=min(near)
assert set(labels.unique().tolist())=={1,2}
print('expanded instance areas:',[(labels==i).sum().item() for i in [1,2]])
