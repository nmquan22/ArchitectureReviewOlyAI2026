import torch
# Hai models cùng vocab; tính mixture tại đúng cùng prefix.
a=torch.tensor([[2.,1.,-1.,0.]])
b=torch.tensor([[.5,2.,-1.,0.]])
p=(a.softmax(-1)+b.softmax(-1))/2
allowed=torch.tensor([[1,1,0,1]],dtype=torch.bool)
p=p*allowed; p=p/p.sum(-1,keepdim=True)
next_token=p.argmax(-1)
assert p[0,2]==0 and torch.allclose(p.sum(-1),torch.ones(1))
print('mixture',p.tolist(),'next',next_token.tolist())
