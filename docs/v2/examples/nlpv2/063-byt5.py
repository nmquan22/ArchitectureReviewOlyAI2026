import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
s='Tiếng Việt';b=s.encode('utf-8');ids=torch.tensor(list(b));out=bytes(ids.tolist()).decode('utf-8')
assert out==s and len(b)>len(s)
print('characters / UTF8 bytes:',len(s),len(b))
try:bytes('ệ'.encode('utf-8')[:1]).decode('utf-8')
except UnicodeDecodeError:print('partial multibyte character invalid, as expected')
