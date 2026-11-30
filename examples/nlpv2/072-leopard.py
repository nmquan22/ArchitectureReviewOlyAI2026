import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
h=torch.randn(9,16);labels=torch.tensor([0,0,0,1,1,1,2,2,2]);generator=nn.Linear(16,17)
params=torch.stack([generator(h[labels==c]).mean(0) for c in range(3)]);w,b=params[:,:16],params[:,16];q=torch.randn(4,16);logits=q@w.T+b
assert logits.shape==(4,3)
print('support-generated classifier:',tuple(w.shape))
