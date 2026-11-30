import torch
from sklearn.metrics import f1_score
z1=torch.tensor([[3.,1.],[1.,3.],[2.,1.],[1.,2.]])
z2=torch.tensor([[2.,0.],[0.,2.],[1.,2.],[0.,3.]])
y=torch.tensor([0,1,0,1])
p=(z1.softmax(-1)+z2.softmax(-1))/2
pred=p.argmax(-1)
score=f1_score(y.numpy(),pred.numpy(),average='macro')
T=torch.tensor(1.5)
assert torch.equal(z1.argmax(-1),(z1/T).argmax(-1))
print('toy macro-F1',score,'NLL',float(torch.nn.functional.nll_loss(p.log(),y)))
