"""Validate chapter coverage, code syntax, inlined examples and all local HTML links."""
import ast,json,re,sys
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit,unquote
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];errors=[]
cat=json.loads((ROOT/'content/catalog.json').read_text())
for track in ['vision','nlp']:
    entries=[x for x in cat if x['track']==track]
    if len(entries)<30:errors.append(track+' has fewer than 30 chapters')
    if {x['number'] for x in entries}!=set(range(1,33)):errors.append(track+' numbers missing')
for i in cat:
    md=(ROOT/i['path']).read_text();code=(ROOT/i['example']).read_text()
    try:ast.parse(code)
    except SyntaxError as e:errors.append(str(e))
    match=re.search(r'```python\n(.*?)```',md,re.S)
    if not match or match[1].strip()!=code.strip():errors.append('Inline code drift '+i['id'])
    for n in range(1,10):
        if f'## {n}.' not in md:errors.append('Missing section '+i['id']+' '+str(n))
    if len(md.split())<330:errors.append('Unusually short chapter '+i['id'])
    try:ET.parse(ROOT/'docs/assets/diagrams'/f'{i["id"]}.svg')
    except Exception as e:errors.append(str(e))
class Links(HTMLParser):
    def __init__(self):super().__init__();self.targets=[];self.ids=set();self.h1=0
    def handle_starttag(self,tag,attrs):
        d=dict(attrs)
        if 'id' in d:self.ids.add(d['id'])
        if tag=='h1':self.h1+=1
        for a in ['href','src']:
            if a in d:self.targets.append(d[a])
parsed={}
for p in (ROOT/'docs').rglob('*.html'):
    parser=Links();parser.feed(p.read_text());parsed[p.resolve()]=parser
    if parser.h1!=1:errors.append(f'{p}: h1 count {parser.h1}')
for p,parser in parsed.items():
    for target in parser.targets:
        u=urlsplit(target)
        if u.scheme or u.netloc or not u.path and not u.fragment:continue
        q=(p.parent/unquote(u.path)).resolve() if u.path else p
        if not q.exists():errors.append(f'{p.relative_to(ROOT)} missing {target}')
        elif u.fragment and q in parsed and unquote(u.fragment) not in parsed[q].ids:errors.append(f'{p.name} missing fragment {target}')
for p in ROOT.glob('scripts/*.py'):ast.parse(p.read_text())
if errors:
    print('\n'.join(errors));sys.exit(1)
print(f'PASS: {len(cat)} chapters; {len(parsed)} HTML pages; matching examples; SVG XML; local links and anchors.')
