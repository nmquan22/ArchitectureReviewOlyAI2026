import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(2,20,24);down=nn.Conv1d(24,32,4,stride=4)(x.transpose(1,2));enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(32,4,64,batch_first=True),1)
h=enc(down.transpose(1,2));up=F.interpolate(h.transpose(1,2),size=20,mode='linear',align_corners=False).transpose(1,2)
y=nn.Linear(56,8)(torch.cat([x,up],-1));assert y.shape==(2,20,8)
print('coarse/fine lengths:',h.shape[1],y.shape[1])
