import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
s=torch.tensor(2.);target=s+torch.randn(200000)
est=target.mean();biased=(target+.4).mean()
assert abs(est.item()-2)<.02 and abs(biased.item()-2.4)<.02
print('zero-mean / biased optimum:',est.item(),biased.item())
