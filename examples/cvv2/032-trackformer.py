import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
dec=nn.TransformerDecoder(nn.TransformerDecoderLayer(32,4,64,batch_first=True,dropout=0),1)
track=torch.randn(1,3,32,requires_grad=True);new=nn.Parameter(torch.randn(1,5,32));mem=torch.randn(1,16,32)
h=dec(torch.cat([track,new],1),mem);box=nn.Linear(32,4)(h).sigmoid()
box.sum().backward();assert track.grad is not None
print('track/new outputs:',tuple(box[:,:3].shape),tuple(box[:,3:].shape))
