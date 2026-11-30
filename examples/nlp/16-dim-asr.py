import torch
from torch import nn
features=torch.randn(4,32)
head=nn.Linear(32,2)
pred=1+8*head(features).sigmoid()
y=torch.tensor([[7.8,7.1],[2.5,6.7],[5.,4.8],[8.2,3.2]])
loss=nn.functional.mse_loss(pred,y); loss.backward()
rmse=loss.detach().sqrt()
assert ((pred>=1)&(pred<=9)).all()
print('pred',pred.detach().tolist(),'toy RMSE',float(rmse))
