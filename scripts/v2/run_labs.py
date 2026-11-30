"""Run mechanism labs offline on synthetic inputs; does not evaluate paper benchmarks."""
from pathlib import Path
import argparse,contextlib,gc,hashlib,io,json,runpy,time,traceback
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--track',choices=['cvv2','nlpv2','all'],default='all');p.add_argument('--report',default='outputs/v2/labs.json');a=p.parse_args()
tracks=['cvv2','nlpv2'] if a.track=='all' else [a.track];rows=[]
for path in sorted(p for t in tracks for p in (ROOT/f'examples/{t}').glob('*.py')):
 start=time.monotonic();buf=io.StringIO();ok=True;error=''
 try:
  with contextlib.redirect_stdout(buf),contextlib.redirect_stderr(buf):runpy.run_path(str(path),run_name='__main__')
 except Exception:
  ok=False;error=traceback.format_exc()
 rows.append(dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),passed=ok,seconds=round(time.monotonic()-start,3),output=buf.getvalue()[-3500:],error=error))
 print('PASS' if ok else 'FAIL',path.name,error[-200:],flush=True);gc.collect()
report=dict(scope='Offline mechanism/API checks on synthetic tensors; not benchmark reproduction or accuracy validation.',passed=sum(r['passed'] for r in rows),total=len(rows),results=rows)
dest=ROOT/a.report;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(report['passed'],'/',report['total']);raise SystemExit(0 if all(r['passed'] for r in rows) else 1)
