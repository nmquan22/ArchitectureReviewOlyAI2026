import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
rows=[(0,20),(20,40)];cols=[(0,30),(30,60),(60,90)];cells=[]
for r,(y0,y1) in enumerate(rows):
 for c,(x0,x1) in enumerate(cols):cells.append((r,c,(x0,y0,x1,y1)))
span={'row':0,'cols':[0,1],'box':(0,0,60,20)}
kept=[x for x in cells if not (x[0]==0 and x[1] in span['cols'])]
assert len(kept)+1==5
print('canonical cells including merged header:',len(kept)+1)
