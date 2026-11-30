import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
frames=torch.randn(9,1,16);head=nn.Linear(16,12);units=torch.tensor([3,4,4,7]);loss=nn.CTCLoss(blank=0)(head(frames).log_softmax(-1),units,torch.tensor([9]),torch.tensor([4]))
embed=nn.Embedding(12,24)(units);assert embed.shape==(4,24) and torch.isfinite(loss)
print('speech-unit loss / unit sequence:',loss.item(),tuple(embed.shape))
