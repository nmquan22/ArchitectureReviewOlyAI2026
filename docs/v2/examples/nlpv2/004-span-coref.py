import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
logits=torch.tensor([.2,1.1,.9,-.5],requires_grad=True)
gold=torch.tensor([False,True,True,False])
logp=logits.log_softmax(0)
loss=-torch.logsumexp(logp[gold],0)
loss.backward();assert loss<=-logp[1]
print('marginal antecedent loss',loss.item())
