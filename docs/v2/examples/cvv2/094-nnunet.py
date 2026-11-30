import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
spacing=torch.tensor([5.,.8,.8]);fov=torch.tensor([100.,160.,160.]);patch=torch.ceil(fov/spacing).long();voxels=int(patch.prod())
assert patch.tolist()==[20,200,200]
print('anisotropic patch / voxels:',patch.tolist(),voxels)
