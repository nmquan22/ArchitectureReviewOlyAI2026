import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
supported=torch.tensor([1.,1.,0.,1.,0.]);score=supported.mean();short=torch.tensor([1.]).mean()
assert short>score
print('fullanswer factualprecision:',score.item(),'singlefactanswer:',short.item(),'coverage must be measured separately')
