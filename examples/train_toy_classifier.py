"""Complete small train/val loop on synthetic, learnable data, no external files."""
import random
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
random.seed(42);torch.manual_seed(42);torch.set_num_threads(2)
g=torch.Generator().manual_seed(123)
x=torch.randn(320,16,generator=g); y=(x[:,:4].sum(-1)>0).long()
train=DataLoader(TensorDataset(x[:256],y[:256]),batch_size=32,shuffle=True,
    generator=torch.Generator().manual_seed(42))
val=DataLoader(TensorDataset(x[256:],y[256:]),batch_size=64)
model=nn.Sequential(nn.Linear(16,32),nn.ReLU(),nn.Linear(32,2))
opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.01)
schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=12)
best=-1.;out=Path('outputs');out.mkdir(exist_ok=True)
for epoch in range(12):
    model.train()
    for features,labels in train:
        opt.zero_grad(set_to_none=True)
        loss=nn.functional.cross_entropy(model(features),labels)
        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    schedule.step();model.eval();correct=total=0
    with torch.inference_mode():
        for features,labels in val:
            correct+=(model(features).argmax(-1)==labels).sum().item();total+=len(labels)
    score=correct/total
    if score>best:
        best=score
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),
            scheduler=schedule.state_dict(),epoch=epoch,seed=42,
            class_map={'nonpositive_sum':0,'positive_sum':1},
            config={'input_dim':16,'hidden_dim':32},val_accuracy=score),out/'toy_best.pt')
print('best synthetic val accuracy',best)
assert best>.8,'The toy task should learn; inspect data/loss if it does not.'
