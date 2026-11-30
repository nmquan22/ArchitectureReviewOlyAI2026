import torch
from torchcrf import CRF
emissions=torch.randn(2,4,5,requires_grad=True)
tags=torch.tensor([[1,2,0,0],[3,4,0,0]])
mask=torch.tensor([[1,1,1,1],[1,1,0,0]],dtype=torch.bool)
crf=CRF(5,batch_first=True)
loss=-crf(emissions,tags,mask=mask,reduction='mean')
loss.backward(); pred=crf.decode(emissions,mask=mask)
assert [len(x) for x in pred]==[4,2]
print(pred,float(loss.detach()))
