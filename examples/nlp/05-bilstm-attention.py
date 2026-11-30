import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence
ids=torch.tensor([[2,3,4,5],[6,7,0,0]]); lengths=torch.tensor([4,2])
emb=nn.Embedding(30,16,padding_idx=0)
rnn=nn.LSTM(16,24,batch_first=True,bidirectional=True)
score=nn.Linear(48,1); head=nn.Linear(48,3)
packed=pack_padded_sequence(emb(ids),lengths,batch_first=True,enforce_sorted=False)
h,_=rnn(packed); h,_=pad_packed_sequence(h,batch_first=True,total_length=4)
a=score(h).squeeze(-1).masked_fill(ids.eq(0),-1e9).softmax(-1)
z=head((h*a[...,None]).sum(1))
loss=nn.functional.cross_entropy(z,torch.tensor([0,1])); loss.backward()
print(tuple(h.shape),float(loss.detach()))
