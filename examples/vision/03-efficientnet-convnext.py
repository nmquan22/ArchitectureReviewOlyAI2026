import torch
from torchvision.models import efficientnet_b0, convnext_tiny
for builder in (efficientnet_b0,convnext_tiny):
    m = builder(weights=None,num_classes=3).eval()
    with torch.inference_mode():
        z = m(torch.randn(1,3,64,64))
    assert z.shape == (1,3)
    print(builder.__name__, sum(p.numel() for p in m.parameters()),tuple(z.shape))
