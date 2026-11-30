import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
graph={'w':[('ARG0','b'),('ARG1','g')],'b':[('name','n')],'g':[('ARG0','b')],'n':[]}
seen=set()
def dfs(node):
    if node in seen:return '@'+node
    seen.add(node)
    return '('+node+''.join(' :'+r+' '+dfs(v) for r,v in graph[node])+')'
y=dfs('w'); assert '@b' in y
print('reentrant serialization',y)
