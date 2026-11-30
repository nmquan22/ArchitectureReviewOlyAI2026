import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
g=torch.tensor([1.,.5,-.2]);c=torch.tensor([.3,1.2,.8]);ids=torch.tensor([1,3,1]);allscore=torch.cat([g,c]);prob=allscore.softmax(0)
out=torch.zeros(4);out[:3]=prob[:3];out.scatter_add_(0,ids,prob[3:])
assert torch.allclose(out.sum(),torch.tensor(1.))
print('shared-normalizer word probabilities:',out.tolist())
