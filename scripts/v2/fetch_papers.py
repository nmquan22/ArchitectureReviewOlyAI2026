"""Download primary PDFs to a disposable cache; retain provenance metadata in repo."""
from pathlib import Path
import concurrent.futures,json,time,urllib.request,hashlib,re,argparse
import fitz
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=5);p.add_argument('--limit',type=int,default=0);a=p.parse_args()
CACHE=ROOT.parent/'v2-paper-cache';CACHE.mkdir(exist_ok=True)
items=sum([json.loads((ROOT/f'content/{t}/catalogue.json').read_text()) for t in ['cvv2','nlpv2']],[])
if a.limit:items=items[:a.limit]
def fetch(i):
 dest=CACHE/(i['id']+'.pdf')
 try:
  if not i['pdf']:return dict(id=i['id'],ok=False,error='Primary source has no PDF yet')
  urlfile=dest.with_suffix('.source-url')
  if not dest.exists() or not urlfile.exists() or urlfile.read_text()!=i['pdf']:
   req=urllib.request.Request(i['pdf'],headers={'User-Agent':'ArchitectureReviewStudy/2.0 (personal educational reading)'})
   with urllib.request.urlopen(req,timeout=65) as r:data=r.read(45_000_000)
   if not data.startswith(b'%PDF-'):raise ValueError('Not a PDF: '+data[:80].decode(errors='replace'))
   dest.write_bytes(data);urlfile.write_text(i['pdf'])
  doc=fitz.open(dest);first=doc[0].get_text();figures=[]
  for pn,page in enumerate(doc):
   for b in page.get_text('blocks'):
    text=b[4].strip()
    if re.match(r'^(?:Figure|Fig\.)\s*\d+[.:\s]',text,re.I):
     figures.append(dict(page=pn+1,bbox=list(b[:4]),caption=text[:1800]))
  # Short source reading excerpts are internal research notes, not reproduced book prose.
  (CACHE/(i['id']+'.txt')).write_text('\n\n'.join(doc[p].get_text() for p in range(min(5,len(doc)))))
  return dict(id=i['id'],ok=True,pdf_url=i['pdf'],pages=len(doc),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),first_page_title_excerpt=' '.join(first.split()[:25]))
 except Exception as e:return dict(id=i['id'],ok=False,error=str(e))
results=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
 for r in pool.map(fetch,items):
  results.append(r);print(r['id'],'OK' if r['ok'] else r['error'][:120],flush=True)
(ROOT/'research/v2/papers.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
print('DONE',sum(x['ok'] for x in results),'/',len(results),flush=True)
