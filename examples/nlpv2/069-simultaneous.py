import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
s,t,k=9,6,3;g=torch.minimum(torch.arange(1,t+1)+k-1,torch.tensor(s));mask=torch.arange(s)[None,:]>=g[:,None]
assert (~mask[0]).sum()==3 and (~mask[3]).sum()==6
print('source tokens read per target step:',g.tolist())
