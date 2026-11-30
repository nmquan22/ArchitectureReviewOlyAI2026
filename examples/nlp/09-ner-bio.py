import torch
from transformers import BertConfig,BertForTokenClassification
cfg=BertConfig(vocab_size=40,hidden_size=32,num_hidden_layers=1,
    num_attention_heads=4,intermediate_size=64,num_labels=5)
m=BertForTokenClassification(cfg)
ids=torch.tensor([[2,5,6,7,3,0]])
# CLS, word1-first, word1-continuation, word2, SEP, PAD
labels=torch.tensor([[-100,1,-100,0,-100,-100]])
out=m(input_ids=ids,attention_mask=ids.ne(0),labels=labels)
out.loss.backward(); assert out.logits.shape==(1,6,5)
print(float(out.loss.detach()))
