import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
seg=[['a','b','c'],['ab','c'],['a','bc']];p={'a':.2,'b':.2,'c':.2,'ab':.15,'bc':.25}
w=torch.tensor([torch.tensor([p[u] for u in s]).prod() for s in seg]);prob=(w**.5);prob=prob/prob.sum();idx=torch.multinomial(prob,8,replacement=True)
assert torch.allclose(prob.sum(),torch.tensor(1.))
print('segmentation probabilities / samples:',prob.tolist(),idx.tolist())
