import torch
from transformers import T5Config,T5ForConditionalGeneration
cfg=T5Config(vocab_size=50,d_model=32,d_ff=64,num_layers=1,
    num_decoder_layers=1,num_heads=4,pad_token_id=0,eos_token_id=2,
    decoder_start_token_id=0)
m=T5ForConditionalGeneration(cfg)
src=torch.tensor([[5,6,2,0],[7,8,9,2]])
labels=torch.tensor([[10,11,2,-100],[12,13,14,2]])
out=m(input_ids=src,attention_mask=src.ne(0),labels=labels)
out.loss.backward(); m.eval()
with torch.inference_mode(): pred=m.generate(input_ids=src,attention_mask=src.ne(0),max_new_tokens=5)
assert pred.shape[0]==2
print(float(out.loss.detach()),pred.tolist())
