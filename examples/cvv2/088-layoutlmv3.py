import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
from transformers import LayoutLMv3Config,LayoutLMv3Model
c=LayoutLMv3Config(vocab_size=50,hidden_size=24,num_hidden_layers=1,num_attention_heads=4,intermediate_size=48,coordinate_size=4,shape_size=4,input_size=32,patch_size=8,max_position_embeddings=64)
m=LayoutLMv3Model(c).eval();ids=torch.tensor([[1,7,8,2]]);box=torch.tensor([[[0,0,0,0],[10,20,200,60],[250,20,500,60],[1000,1000,1000,1000]]])
with torch.no_grad():o=m(input_ids=ids,bbox=box,pixel_values=torch.rand(1,3,32,32))
assert o.last_hidden_state.shape==(1,21,24)
print('text + image tokens:',tuple(o.last_hidden_state.shape))
