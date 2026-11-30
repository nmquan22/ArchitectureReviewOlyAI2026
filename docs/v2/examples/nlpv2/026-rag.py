import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
logdoc=torch.tensor([.6,.4]).log();logp=torch.tensor([[.9,.2],[.3,.8]]).log()
seq=torch.logsumexp(logdoc+logp.sum(1),0)
tok=torch.logsumexp(logdoc[:,None]+logp,0).sum()
assert not torch.allclose(seq,tok)
print('sequence/token likelihood:',seq.exp().item(),tok.exp().item())
