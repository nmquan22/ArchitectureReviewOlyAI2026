import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
patches=torch.randn(3,16,12)
x=patches.reshape(-1,12); x=x-x.mean(0)
u,s,vh=torch.linalg.svd(x,full_matrices=False)
rgb=(x@vh[:3].T).reshape(3,4,4,3)
rgb=(rgb-rgb.amin())/(rgb.amax()-rgb.amin()).clamp_min(1e-6)
assert rgb.shape==(3,4,4,3)
print('PCA variance fractions',(s[:3].square()/s.square().sum()).tolist())
