"""Original, exact mechanism summaries supplementing primary-paper crops."""
from pathlib import Path
import json,html,re
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'docs/assets/flows-v2';OUT.mkdir(exist_ok=True)
# Nodes: (label, column, row). Layout uses at most three columns.
D={
'cvv2-001':([('Image patches',1,0),('Visible patches',0,1),('Masked targets',2,1),('Encoder',0,2),('Restore order + masks',1,3),('Light decoder',1,4),('Masked-pixel loss',1,5)],[(0,1),(0,2),(1,3),(3,4),(4,5),(5,6),(2,6)]),
'cvv2-020':([('Network A losses',0,0),('Network B losses',2,0),('Clean/noisy split B',0,1),('Clean/noisy split A',2,1),('Co-refine / co-guess',1,2),('Mix labeled + unlabeled',1,3),('Train both networks',1,4)],[(0,2),(1,3),(2,4),(3,4),(4,5),(5,6)]),
'cvv2-021':([('Image A features',0,0),('Image B features',2,0),('Self + cross attention',1,1),('Coarse confidence',1,2),('Mutual matches',0,3),('Fine feature windows',2,3),('Subpixel refinement',1,4)],[(0,2),(1,2),(2,3),(3,4),(4,5),(5,6)]),
'cvv2-035':([('Current frame',1,0),('Query features',1,1),('Working / long memory',0,2),('Sensory state',2,2),('Memory readout',1,3),('Mask decoder',1,4),('Write / consolidate',0,5)],[(0,1),(1,4),(2,4),(3,5),(4,5),(5,6),(6,2)]),
'cvv2-048':([('Image + hole mask',1,0),('Local convolutions',0,1),('FFT + learned mixing',2,1),('Local/global exchange',1,2),('Inverse FFT branch',2,3),('Inpainting decoder',1,4),('Perceptual / image loss',1,5)],[(0,1),(0,2),(1,3),(2,4),(4,3),(3,5),(5,6)]),
'cvv2-060':([('Image x',1,0),('Analysis y',1,1),('Quantize y',0,2),('Hyper-analysis z',2,2),('Encode / decode z',2,3),('Conditional entropy y',1,4),('Synthesis image',1,5)],[(0,1),(1,2),(1,3),(3,4),(4,5),(2,5),(5,6)]),
'cvv2-067':([('SfM points',1,0),('Gaussian parameters',1,1),('Camera projection',0,2),('Adaptive densification',2,2),('Tile rasterization',0,3),('Photometric loss',1,4)],[(0,1),(1,2),(1,3),(3,1),(2,4),(4,5),(5,1)]),
'cvv2-075':([('Noise x0',0,0),('Data x1',2,0),('Sample t / interpolate',1,1),('Target velocity x1-x0',2,2),('Velocity network',0,2),('Velocity MSE',1,3),('ODE at inference',0,4)],[(0,2),(1,2),(0,3),(1,3),(2,4),(3,5),(4,5),(4,6)]),
'cvv2-083':([('Image encoder',0,0),('Target permutation',2,0),('Position queries',0,1),('Content visibility mask',2,1),('Decoder + image context',1,2),('Character / EOS logits',1,3),('AR draft',0,4),('Cloze refinement',2,4)],[(0,4),(1,3),(2,4),(3,4),(4,5),(5,6),(6,7),(7,4)]),
'cvv2-093':([('Normal image',1,0),('Local feature encoder',0,1),('Global bottleneck',2,1),('Local regressor',0,2),('Global regressor',2,2),('Local discrepancy',0,3),('Global discrepancy',2,3),('Combined anomaly map',1,4)],[(0,1),(0,2),(0,3),(0,4),(1,2),(1,5),(3,5),(2,6),(4,6),(5,7),(6,7)]),
'nlpv2-005':([('Span representations',1,0),('Mention / pair scores',0,1),('Candidate pruning',2,1),('Antecedent distribution',1,2),('Weighted context',0,3),('Gated span update',2,3),('Repeat pair scoring',1,4)],[(0,1),(0,2),(1,3),(2,3),(3,4),(0,5),(4,5),(5,6)]),
'nlpv2-018':([('Words + subword map',1,0),('Contextual encoder',1,1),('NNW links',0,2),('THW typed closures',2,2),('Path decoding',1,3),('Nested/discontinuous spans',1,4)],[(0,1),(1,2),(1,3),(2,4),(3,4),(4,5)]),
'nlpv2-026':([('Query x',1,0),('Retriever p(z|x)',0,1),('Generator per document',2,1),('Document weights',0,2),('Token log-probabilities',2,2),('Sequence or token marginal',1,3),('Answer probability',1,4)],[(0,1),(0,2),(1,2),(1,3),(2,4),(3,5),(4,5),(5,6)]),
'nlpv2-036':([('Current draft',1,0),('Deletion head',0,1),('Gap insertion head',2,1),('Draft with placeholders',1,2),('Token-fill head',1,3),('New draft / stop check',1,4)],[(0,1),(1,2),(1,3),(2,3),(3,4),(4,5),(5,0)]),
'nlpv2-041':([('Question tokens',0,0),('DB schema nodes',2,0),('Name/value/key relations',1,1),('Relation-aware attention',1,2),('AST decoder',0,3),('Schema pointers',2,3),('SQL structure',1,4)],[(0,2),(1,2),(0,3),(1,3),(2,3),(3,4),(3,5),(4,6),(5,6)]),
'nlpv2-057':([('Current token x_t',1,0),('Input-dependent B,C,dt',0,1),('Stable A parameter',2,1),('Discretized recurrence',1,2),('Previous state',0,3),('Updated state',2,3),('Output + gate',1,4)],[(0,1),(1,3),(2,3),(4,3),(3,5),(5,6),(0,6)]),
'nlpv2-070':([('Speech frames',0,0),('Discrete units',1,0),('Text sequences',2,0),('Speech encoder',0,1),('Shared unit encoder',1,2),('Text decoder',2,3),('S2U / masked unit / U2T',1,4)],[(0,3),(1,4),(3,4),(4,5),(2,5),(3,6),(4,6),(5,6)]),
'nlpv2-076':([('Task A loss',0,0),('Task B loss',2,0),('Shared gradient g_A',0,1),('Shared gradient g_B',2,1),('Negative dot product?',1,2),('Conditional projections',1,3),('Aggregate + update',1,4)],[(0,2),(1,3),(2,4),(3,4),(4,5),(5,6)]),
'nlpv2-089':([('Clean run / save states',0,0),('Corrupt subject',2,0),('Patch selected state',1,1),('Recompute downstream',1,2),('Clean answer probability',0,3),('Patched answer probability',2,3),('Recovery by layer/token',1,4)],[(0,2),(1,2),(2,3),(0,4),(3,5),(4,6),(5,6)]),
'nlpv2-098':([('Generated answer',1,0),('Atomic fact decomposition',1,1),('Fact queries',0,2),('Knowledge corpus',2,2),('Retrieve evidence',1,3),('Support verifier',1,4),('Precision + coverage audit',1,5)],[(0,1),(1,2),(2,4),(3,4),(4,5),(1,5),(5,6)])
}
for id,(nodes,edges) in D.items():
 width=740;height=(max(n[2] for n in nodes)+1)*100+60;pos=[]
 s=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title"><title id="title">{id}: original explanatory mechanism flow</title><defs><marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10" fill="#617795"/></marker></defs>',f'<rect width="{width}" height="{height}" rx="14" fill="#f1f5fb"/>']
 for text,col,row in nodes:pos.append((25+col*240,35+row*100))
 for a,b in edges:
  x,y=pos[a];u,v=pos[b];sx,sy=x+110,y+55;ex,ey=u+110,v
  if v<=y:
   side=width-8;path=f'M{sx},{sy} C{side},{sy} {side},{max(8,ey-20)} {ex},{ey}'
  else:path=f'M{sx},{sy} C{sx},{(sy+ey)/2} {ex},{(sy+ey)/2} {ex},{ey}'
  s.append(f'<path d="{path}" fill="none" stroke="#617795" stroke-width="1.8" marker-end="url(#a)"/>')
 for (text,col,row),(x,y) in zip(nodes,pos):
  s.append(f'<rect x="{x}" y="{y}" width="220" height="55" rx="8" fill="white" stroke="#2867aa" stroke-width="1.5"/><text x="{x+110}" y="{y+33}" text-anchor="middle" font-family="Arial,sans-serif" font-size="13" fill="#14375d">{html.escape(text)}</text>')
 s.append('</svg>');(OUT/(id+'.svg')).write_text(''.join(s))
 track=id.split('-')[0];items=json.loads((ROOT/f'content/{track}/catalogue.json').read_text());item=next(i for i in items if i['id']==id);p=ROOT/f'content/{track}/{item["slug"]}.md';src=p.read_text();src=re.sub(r'<!-- OWN_FLOW_START -->.*?<!-- OWN_FLOW_END -->\n*','',src,flags=re.S)
 block=f'''<!-- OWN_FLOW_START -->
## Sơ đồ cơ chế để đối chiếu

![Sơ đồ giải thích tự vẽ: {item['title']}](../../docs/assets/flows-v2/{id}.svg)

*Sơ đồ giải thích tự vẽ từ cơ chế trong bài. Các nhánh train/inference cần đọc cùng phần mô tả và hình paper phía dưới.*
<!-- OWN_FLOW_END -->

'''
 src=src.replace('## Đọc hình gốc trong paper',block+'## Đọc hình gốc trong paper');p.write_text(src)
print('Original mechanism diagrams:',len(D))
