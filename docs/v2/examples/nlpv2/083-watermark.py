import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
import hashlib,math
key='study-only';vocab=100;gamma=.25;hits=0;seq=[3,7,4,8,9,1,6,2]
for prev,tok in zip(seq,seq[1:]):
 digest=hashlib.sha256(f'{key}:{prev}:{tok}'.encode()).digest();hits+=int.from_bytes(digest[:8],'big')/2**64<gamma
T=len(seq)-1;z=(hits-gamma*T)/math.sqrt(T*gamma*(1-gamma))
print('toy keyedgreenhits/z (too shortforinference):',hits,z)
