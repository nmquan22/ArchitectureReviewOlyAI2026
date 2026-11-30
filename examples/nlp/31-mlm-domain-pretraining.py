import torch
from transformers import BertConfig,BertForMaskedLM
cfg=BertConfig(vocab_size=40,hidden_size=32,num_hidden_layers=1,
    num_attention_heads=4,intermediate_size=64,pad_token_id=0)
m=BertForMaskedLM(cfg)
ids=torch.tensor([[2,5,6,7,3,0],[2,8,9,10,3,0]])
labels=torch.full_like(ids,-100); labels[:,2]=ids[:,2]
masked=ids.clone(); masked[:,2]=4 # MASK id=4 trong toy vocab
out=m(input_ids=masked,attention_mask=ids.ne(0),labels=labels)
out.loss.backward(); assert out.logits.shape==(2,6,40)
print(float(out.loss.detach()))
