import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.linspace(-1,1,32);base=torch.exp(-((x-.1)/.15)**2)
u=torch.arange(-2,3.);coords=x[None,:]+u[:,None]*(2/31)
grid=torch.stack([coords,torch.zeros_like(coords)],-1)[None]
views=F.grid_sample(base.view(1,1,1,32),grid,align_corners=True).squeeze()
assert views.shape==(5,32)
print('EPI peak indices:',views.argmax(1).tolist())
