import torch
from transformers import BertConfig,BertModel
cfg=BertConfig(vocab_size=100,hidden_size=32,num_hidden_layers=2,
    num_attention_heads=4,intermediate_size=64,max_position_embeddings=64,
    pad_token_id=0)
m=BertModel(cfg)
ids=torch.tensor([[2,5,6,3,0],[2,7,8,9,3]])
h=m(input_ids=ids,attention_mask=ids.ne(0)).last_hidden_state
mask=ids.ne(0)[...,None]
pooled=(h*mask).sum(1)/mask.sum(1)
assert h.shape==(2,5,32)
print(tuple(h.shape),tuple(pooled.shape))
