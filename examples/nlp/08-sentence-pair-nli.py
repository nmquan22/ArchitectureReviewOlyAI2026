import torch
from transformers import BertConfig,BertForSequenceClassification
cfg=BertConfig(vocab_size=80,hidden_size=32,num_hidden_layers=1,
    num_attention_heads=4,intermediate_size=64,num_labels=3)
m=BertForSequenceClassification(cfg)
# 2=CLS,3=SEP; A rồi B. Các ID chỉ là ví dụ tổng hợp.
ids=torch.tensor([[2,5,6,3,7,8,3]])
segments=torch.tensor([[0,0,0,0,1,1,1]])
out=m(input_ids=ids,token_type_ids=segments,
    attention_mask=torch.ones_like(ids),labels=torch.tensor([2]))
out.loss.backward(); assert out.logits.shape==(1,3)
print(float(out.loss.detach()))
