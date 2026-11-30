import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
gold=[{('PageA',2),('PageB',4)},{('PageC',1)}];pred={('PageA',2)}
complete=any(g<=pred for g in gold);assert not complete
pred.add(('PageB',4));assert any(g<=pred for g in gold)
print('complete multi-page evidence recovered')
