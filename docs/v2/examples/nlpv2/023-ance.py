import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
d=F.normalize(torch.randn(200,32),dim=-1);gold=17;q=d[gold]+.1*torch.randn(32)
s=q@d.T;s[gold]=-torch.inf;hard=s.topk(5).indices
assert gold not in hard.tolist()
print('hard negative similarities:',s[hard].tolist(),'random',s[90].item())
