import torch
from torch import nn
encoder=nn.LSTM(32,32,bidirectional=True,batch_first=True)
head=nn.Linear(64,8) # 0 là CTC blank
features=torch.randn(2,12,32)
h,_=encoder(features); logp=head(h).log_softmax(-1).transpose(0,1)
targets=torch.tensor([1,2,2,3,4],dtype=torch.long)
loss=nn.CTCLoss(blank=0,zero_infinity=True)(logp,targets,
    torch.tensor([12,12]),torch.tensor([3,2]))
loss.backward()
assert torch.isfinite(loss)
print(tuple(logp.shape),float(loss.detach()))
