import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
import json
record={'total':'120000','items':[{'name':'tea','price':'20000'}]};tokens=json.dumps(record,ensure_ascii=False)
parsed=json.loads(tokens)
assert set(parsed)=={'total','items'} and isinstance(parsed['items'],list)
def valid(x):return isinstance(x.get('total'),str) and all(set(i)=={'name','price'} for i in x.get('items',[]))
assert valid(parsed)
print('structured target:',tokens)
