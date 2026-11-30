import torch
from torch import nn
V,D=20,32
emb=nn.Embedding(V,D)
dec=nn.TransformerDecoder(nn.TransformerDecoderLayer(D,4,64,
    dropout=0.,batch_first=True),num_layers=2)
head=nn.Linear(D,V)
ids=torch.tensor([[1,5,6,7],[1,8,9,0]])
pos=nn.Embedding(16,D)(torch.arange(4))[None]
mask=torch.triu(torch.ones(4,4,dtype=torch.bool),diagonal=1)
h=dec(emb(ids)+pos,torch.randn(2,12,D),tgt_mask=mask,
    tgt_key_padding_mask=ids.eq(0))
z=head(h); labels=torch.tensor([[5,6,7,2],[8,9,2,0]])
loss=nn.functional.cross_entropy(z.flatten(0,1),labels.flatten(),ignore_index=0)
loss.backward(); print(tuple(z.shape),float(loss.detach()))
