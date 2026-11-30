"""Validate authored content, code parity, provenance and static reader links."""
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit,unquote
import hashlib,json,re,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[2];DOCS=ROOT/'docs';errors=[]
def check(ok,msg):
 if not ok:errors.append(msg)
class Page(HTMLParser):
 def __init__(self,text):
  super().__init__();self.links=[];self.ids=set();self.img=[];self.feed(text)
 def handle_starttag(self,tag,attrs):
  a=dict(attrs)
  if 'id' in a:self.ids.add(a['id'])
  if tag in ['a','link','script','img']:
   key='href' if tag in ['a','link'] else 'src'
   if a.get(key):self.links.append(a[key])
  if tag=='img':self.img.append(a)
items=[]
for t in ['cvv2','nlpv2']:
 data=json.loads((ROOT/f'content/{t}/catalogue.json').read_text());items+=data
 check(len({i['id'] for i in data})==len(data) and all(1 <= i['number'] <= 100 for i in data),f'{t}: invalid or duplicate IDs')
 check(len(list((ROOT/f'content/{t}').glob('[0-9]*.md')))==len(data),f'{t}: wrong chapter count')
 for i in data:
  p=ROOT/f'content/{t}/{i["slug"]}.md';s=p.read_text();ex=ROOT/f'examples/{t}/{i["slug"]}.py';page=DOCS/f'v2/{t}/{i["slug"]}.html'
  check(page.exists(),f'missing page:{page}')
  code=re.findall(r'```python\n(.*?)\n```',s,re.S)
  check(len(code)==1 and code[0].strip()==ex.read_text().strip(),f'inline code mismatch:{i["id"]}')
  compile(ex.read_text(),str(ex),'exec')
  check('PAPER_FIGURE:' not in s,f'unresolved figure:{i["id"]}')
  check(f'papers-v2/{i["id"]}.webp' in s,f'paper image absent:{i["id"]}')
  check(len(re.sub(r'```.*?```','',s,flags=re.S).split())>180,f'too little prose:{i["id"]}')
  check(len(re.findall(r'^## ',s,re.M))>=7,f'missing editorial sections:{i["id"]}')
f=json.loads((ROOT/'research/v2/figures.json').read_text());papers={x['id']:x for x in json.loads((ROOT/'research/v2/papers.json').read_text())}
check(len(f)==len(items),'figure manifest count')
for i in items:
 r=f[i['id']];check((ROOT/r['file']).exists(),f'missing crop:{i["id"]}');check(r['source_pdf']==i['pdf'],f'source mismatch:{i["id"]}');check(r['page']>=1 and len(r['crop_pdf_points'])==4,f'bad provenance:{i["id"]}');check(r['width']>=120 and r['height']>=45,f'tiny crop:{i["id"]}');check(papers[i['id']]['ok'],f'failed PDF:{i["id"]}')
for p in (DOCS/'assets/flows-v2').glob('*.svg'):ET.parse(p)
check(len(list((DOCS/'assets/flows-v2').glob('*.svg')))==20,'flow count')
pages={p.resolve():Page(p.read_text()) for p in (DOCS/'v2').rglob('*.html')};check(len(pages)==len(items)+1,'reader page count')
for p,parsed in pages.items():
 for url in parsed.links:
  parts=urlsplit(url)
  if parts.scheme or parts.netloc or not parts.path:continue
  target=(p.parent/unquote(parts.path)).resolve()
  check(target.is_relative_to(DOCS.resolve()) and target.exists(),f'broken link:{p.name}: {url}')
  if parts.fragment and target in pages:check(unquote(parts.fragment) in pages[target].ids,f'broken anchor:{p.name}:{url}')
report=json.loads((ROOT/'outputs/v2/labs.json').read_text());by_path={x['path']:x for x in report['results']}
check(report['total']==len(items) and report['passed']==len(items),'lab report does not cover current catalogue')
for i in items:
 p=f'examples/{i["track"]}/{i["slug"]}.py';r=by_path.get(p,{})
 check(r.get('passed') and r.get('sha256')==hashlib.sha256((ROOT/p).read_bytes()).hexdigest(),f'stale/failed lab:{p}')
result={'chapters':len(items),'paper_crops':len(f),'original_flow_diagrams':20,'reader_pages':len(pages),'labs_passed':report['passed'],'errors':errors,'scope':'Static/link/content and synthetic mechanism/API checks; paper benchmarks and browser rendering not certified by this script.'}
(ROOT/'outputs/v2/validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False));raise SystemExit(bool(errors))
