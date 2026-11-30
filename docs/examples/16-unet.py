import torch
import segmentation_models_pytorch as smp
m=smp.Unet(encoder_name='resnet18',encoder_weights=None,
    in_channels=3,classes=1,activation=None)
x=torch.randn(2,3,64,64); y=(torch.rand(2,1,64,64)>.8).float()
z=m(x)
loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y)
loss=loss+smp.losses.DiceLoss(mode='binary',from_logits=True)(z,y)
loss.backward()
assert z.shape==y.shape
print(tuple(z.shape),float(loss.detach()))
