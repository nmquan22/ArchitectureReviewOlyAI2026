import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
records=[('CompanyA','Alice','10M'),('CompanyA','Bob','20M')];root={}
for rec in records:
 node=root
 for arg in rec:node=node.setdefault(arg,{})
assert len(root['CompanyA'])==2
assert '20M' not in root['CompanyA']['Alice']
print('shared-prefix records:',root)
