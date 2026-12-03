"""Check the published review content, downloads, figures and shared navigation."""
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit,unquote
import hashlib,json,re,sys
from site_navigation import SECTIONS
ROOT=Path(__file__).resolve().parents[1];errors=[]
def check(ok,msg):
 if not ok:errors.append(msg)
class Page(HTMLParser):
 def __init__(self,text):
  super().__init__();self.tags=[];self.ids=[];self.text=[];self.feed(text)
 def handle_starttag(self,tag,attrs):
  a=dict(attrs);self.tags.append((tag,a))
  if 'id' in a:self.ids.append(a['id'])
 def handle_data(self,s):self.text.append(s)
base=ROOT/'content/workshops';catalogue=json.loads((base/'catalogue.json').read_text());total=0;figures=0
check(len(catalogue)>=8,'Original eight Vision workshops must remain')
check(len({x['slug'] for x in catalogue})==len(catalogue),'Duplicate workshop slug')
for item in catalogue:
 slug=item['slug'];d=json.loads((base/slug/'review.json').read_text());path=ROOT/f'docs/workshops/{slug}/index.html';page=Page(path.read_text());total+=len(d['topics'])
 check(len(page.ids)==len(set(page.ids)),slug+': duplicate IDs')
 check(sum(t=='h1' for t,a in page.tags)==1,slug+': one h1')
 sections=[a for t,a in page.tags if t=='section' and a.get('class')=='task-review']
 stages=[a for t,a in page.tags if a.get('class')=='architecture-stage']
 check(len(sections)==len(d['topics']),slug+': topic coverage')
 check(len(stages)==sum(len(t['steps']) for t in d['topics']),slug+': proposed stages missing')
 active=[a for t,a in page.tags if a.get('aria-current')=='page']
 check(len(active)==1 and f'workshops/{slug}/' in active[0]['href'],slug+': current tab')
 text=' '.join(page.text)
 for n,topic in enumerate(d['topics'],1):
  check(f'task-{n}' in page.ids,slug+': missing anchor')
  for field in ['title','why','io','left','right','lesson','evidence_note','budget','note','lab_title']:
   plain=re.sub('<[^>]+>','',topic[field]);plain=re.sub(r'\s+','',plain)
   hay=re.sub(r'\s+','',text)
   check(plain in hay,slug+': omitted content '+field+' '+str(n))
 for tag,a in page.tags:
  for attr in ('href','src'):
   if attr not in a:continue
   u=urlsplit(a[attr])
   if u.scheme or u.netloc:continue
   target=(path.parent/unquote(u.path)).resolve() if u.path else path
   if target.is_dir():target=target/'index.html'
   check(target.exists(),slug+': missing local target '+a[attr])
   if u.fragment and target==path:check(unquote(u.fragment) in page.ids,slug+': missing fragment '+u.fragment)
  if tag=='img' and a.get('id')!='expanded-figure':
   figures+=1;check(bool(a.get('alt')),slug+': empty figure alt')
 check((base/slug/d['filename']).read_bytes()==(path.parent/d['filename']).read_bytes(),slug+': PDF differs')
 alias=(ROOT/f'workshops/{slug}/index.html').read_text()
 check('destination.hash=location.hash' in alias and 'destination.search=location.search' in alias,slug+': deep link forwarding')
for path in (ROOT/'docs').rglob('*.html'):
 page=Page(path.read_text())
 # Every reader exposing the switcher must include all twelve routes and its script.
 if not any('section-navigation' in a.get('class','').split() for t,a in page.tags):continue
 links=[a['href'] for t,a in page.tags if t=='a' and a.get('href')]
 for key,label,url in SECTIONS:check(any(h.endswith(url) for h in links),str(path.relative_to(ROOT))+': missing '+key)
 check(any(t=='script' and a.get('src','').endswith('section-navigation.js') for t,a in page.tags),str(path)+': missing navigation behavior')
check(total==sum(x['topics'] for x in catalogue),'Catalogue topic counts disagree')
if errors:print('\n'.join(errors));sys.exit(1)
print(f'PASS: {len(catalogue)} workshops, {total} sections, {figures} attributed figures; complete prose, downloads, deep links and shared navigation across all readers.')
