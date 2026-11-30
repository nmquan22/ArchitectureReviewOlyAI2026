import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
from transformers import ViTConfig,ViTModel,GPT2Config,GPT2LMHeadModel,VisionEncoderDecoderModel
v=ViTModel(ViTConfig(image_size=32,patch_size=8,hidden_size=32,num_hidden_layers=1,num_attention_heads=4,intermediate_size=64))
c=GPT2Config(vocab_size=30,n_embd=32,n_layer=1,n_head=4,is_decoder=True,add_cross_attention=True,bos_token_id=1,eos_token_id=2,pad_token_id=0)
m=VisionEncoderDecoderModel(encoder=v,decoder=GPT2LMHeadModel(c));m.config.decoder_start_token_id=1;m.config.pad_token_id=0
out=m(pixel_values=torch.rand(1,3,32,32),labels=torch.tensor([[4,8,2]]))
assert torch.isfinite(out.loss)
print('scratch image-to-text loss:',out.loss.item())
