import torch
import torch.nn.functional as F
queries=torch.randn(2,5,32,requires_grad=True)
pixels=torch.randn(2,32,16,16,requires_grad=True)
mask_logits=torch.einsum('bqd,bdhw->bqhw',queries,pixels)
# Demo một query matched; full training cần matcher và class/no-object loss.
target=torch.zeros(2,16,16); target[:,4:12,4:12]=1
loss=F.binary_cross_entropy_with_logits(mask_logits[:,0],target)
loss.backward()
assert mask_logits.shape==(2,5,16,16)
print(tuple(mask_logits.shape),float(loss.detach()))
