import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
dec=nn.Sequential(nn.Linear(11,32),nn.ReLU(),nn.Linear(32,1))
for p in dec.parameters():p.requires_grad_(False)
z=nn.Parameter(torch.zeros(8));x=torch.randn(20,3);target=x.norm(dim=-1,keepdim=True)-1
opt=torch.optim.Adam([z],lr=.05)
for _ in range(3):
 opt.zero_grad();pred=dec(torch.cat([z.expand(20,-1),x],-1));loss=(pred-target).abs().mean()+.01*z.square().sum();loss.backward();opt.step()
assert z.grad is not None
print('latent-fit objective (random frozen decoder):',loss.item())
