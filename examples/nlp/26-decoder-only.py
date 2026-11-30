import torch
from transformers import GPT2Config,GPT2LMHeadModel
cfg=GPT2Config(vocab_size=40,n_positions=32,n_embd=32,n_layer=1,
    n_head=4,bos_token_id=1,eos_token_id=2,pad_token_id=0)
m=GPT2LMHeadModel(cfg)
ids=torch.tensor([[1,5,6,7,8,2]])
labels=ids.clone(); labels[:,:3]=-100 # prompt không chịu LM loss
out=m(input_ids=ids,labels=labels); out.loss.backward()
m.eval()
with torch.inference_mode():
    pre=m(input_ids=ids[:,:3],use_cache=True)
    step=m(input_ids=ids[:,3:4],past_key_values=pre.past_key_values,use_cache=True)
assert step.logits.shape==(1,1,40)
print(float(out.loss.detach()),tuple(step.logits.shape))
