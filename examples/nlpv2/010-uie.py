import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
schema={'Person':{'works_for'},'Organization':set()}
output=[{'type':'Person','text':'Ana','links':[('works_for','Lab')]}]
def valid(records):
    return all(r['type'] in schema and all(k in schema[r['type']] for k,_ in r['links']) for r in records)
assert valid(output)
bad=[{'type':'Person','text':'Ana','links':[('unknown_role','Lab')]}]
assert not valid(bad); print('schema rejects illegal association')
