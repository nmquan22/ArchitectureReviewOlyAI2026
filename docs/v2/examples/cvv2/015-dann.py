import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,scale):ctx.scale=scale;return x.view_as(x)
    @staticmethod
    def backward(ctx,g):return -ctx.scale*g,None
x=torch.tensor([1.,2.],requires_grad=True)
y=Reverse.apply(x,.7); y.sum().backward()
assert torch.allclose(x.grad,torch.tensor([-.7,-.7]))
print('reversed gradient',x.grad.tolist())
