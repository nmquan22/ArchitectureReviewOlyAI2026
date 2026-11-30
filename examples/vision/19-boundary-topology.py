import torch
import torch.nn.functional as F
z=torch.randn(2,1,32,32,requires_grad=True)
y=torch.zeros_like(z); y[:,:,15:17,4:28]=1
p=z.sigmoid()
def erode(x):
    return torch.minimum(-F.max_pool2d(-x,(3,1),1,(1,0)),
        -F.max_pool2d(-x,(1,3),1,(0,1)))
# Soft morphological gradient là boundary proxy; không gắn nhãn clDice.
boundary=lambda x: F.max_pool2d(x,3,1,1)-erode(x)
loss=F.binary_cross_entropy_with_logits(z,y)
loss=loss+.1*F.l1_loss(boundary(p),boundary(y))
loss.backward()
assert torch.isfinite(z.grad).all()
print(float(loss.detach()))
