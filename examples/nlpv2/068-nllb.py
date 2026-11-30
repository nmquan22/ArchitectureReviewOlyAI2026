import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
n=torch.tensor([1000000.,10000.,100.]);p=n/n.sum();balanced=n**.3;balanced=balanced/balanced.sum()
assert balanced[-1]>p[-1]
print('raw / temperature language probabilities:',p.tolist(),balanced.tolist())
