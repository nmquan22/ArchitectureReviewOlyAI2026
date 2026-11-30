import torch
import segmentation_models_pytorch as smp
m=smp.FPN(encoder_name='resnet18',encoder_weights=None,
    classes=1,activation=None,decoder_pyramid_channels=64,
    decoder_segmentation_channels=32)
z=m(torch.randn(2,3,64,64))
y=torch.zeros_like(z); y[:,:,20:40,20:40]=1
loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y)
loss.backward()
assert z.shape==(2,1,64,64)
print(tuple(z.shape),float(loss.detach()))
