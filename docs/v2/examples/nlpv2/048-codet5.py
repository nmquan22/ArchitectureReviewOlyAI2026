import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
from transformers import T5Config,T5ForConditionalGeneration
c=T5Config(vocab_size=64,d_model=32,d_ff=64,num_layers=1,num_decoder_layers=1,num_heads=4,decoder_start_token_id=0,pad_token_id=0,eos_token_id=1)
m=T5ForConditionalGeneration(c);out=m(input_ids=torch.tensor([[3,4,5,1]]),labels=torch.tensor([[9,8,1,-100]]))
out.loss.backward();assert torch.isfinite(out.loss)
print('scratch code-to-text interface loss:',out.loss.item())
