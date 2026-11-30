import torch
from scipy.optimize import linear_sum_assignment
from torchvision.ops import generalized_box_iou
pred = torch.tensor([[.1,.1,.4,.4],[.5,.5,.9,.9],
    [.12,.12,.42,.42]],requires_grad=True)
gt = torch.tensor([[.11,.1,.4,.41],[.52,.5,.9,.88]])
cost = torch.cdist(pred,gt,p=1) - generalized_box_iou(pred,gt)
rows,cols = linear_sum_assignment(cost.detach().numpy())
loss = torch.nn.functional.l1_loss(pred[rows],gt[cols])
loss.backward()
assert len(rows) == len(gt)
print('query→GT',list(zip(rows.tolist(),cols.tolist())))
