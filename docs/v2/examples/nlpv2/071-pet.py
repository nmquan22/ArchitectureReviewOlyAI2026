import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
logits=torch.randn(3,40);verbalizer=torch.tensor([7,23,31]);class_logits=logits[:,verbalizer];p=class_logits.softmax(-1)
assert p.shape==(3,3) and torch.allclose(p.sum(-1),torch.ones(3))
print('verbalized class probabilities:',p.tolist())
