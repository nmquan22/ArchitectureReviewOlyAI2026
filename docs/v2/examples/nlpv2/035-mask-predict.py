import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
y=torch.tensor([4,8,2,9,1,5]);confidence=torch.tensor([.9,.2,.7,.1,.8,.3]);T=4
counts=[]
for t in range(1,T+1):
 k=int(len(y)*(1-t/T));mask=torch.zeros_like(y,dtype=torch.bool);mask[confidence.argsort()[:k]]=True;counts.append(int(mask.sum()))
assert counts==[4,3,1,0]
print('mask counts per iteration:',counts)
