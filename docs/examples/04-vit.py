import torch
from torchvision.models.vision_transformer import VisionTransformer
m = VisionTransformer(image_size=64,patch_size=8,num_layers=2,
    num_heads=4,hidden_dim=128,mlp_dim=256,num_classes=4)
z = m(torch.randn(2,3,64,64))
loss = torch.nn.functional.cross_entropy(z,torch.tensor([0,2]))
loss.backward()
assert z.shape == (2,4)
print(tuple(z.shape),float(loss.detach()))
