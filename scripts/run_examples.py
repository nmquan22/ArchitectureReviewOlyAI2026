"""Run each isolated, offline API smoke example; no dataset/weights download."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('--track',choices=['vision','nlp','all'],default='all')
p.add_argument('--timeout',type=int,default=180)
p.add_argument('--report',default='outputs/example-report.json')
a=p.parse_args()
files=sorted((ROOT/'examples').glob('*/*.py'))
files=[f for f in files if f.parent.name in ('vision','nlp')]
if a.track!='all': files=[f for f in files if f.parent.name==a.track]
results=[]
env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
for f in files:
    start=time.monotonic()
    try:
        r=subprocess.run([sys.executable,str(f)],cwd=ROOT,env=env,text=True,capture_output=True,timeout=a.timeout)
        item={'path':str(f.relative_to(ROOT)),'ok':r.returncode==0,'seconds':round(time.monotonic()-start,2),'stdout':r.stdout.strip(),'stderr':r.stderr.strip()}
    except subprocess.TimeoutExpired:
        item={'path':str(f.relative_to(ROOT)),'ok':False,'seconds':a.timeout,'stderr':'TIMEOUT'}
    results.append(item)
    print(('PASS ' if item['ok'] else 'FAIL ')+item['path']+' '+str(item['seconds'])+'s',flush=True)
    if not item['ok']: print(item['stderr'][-2000:],flush=True)
report=ROOT/a.report;report.parent.mkdir(parents=True,exist_ok=True)
report.write_text(json.dumps({'python':sys.version,'results':results,'passed':sum(r['ok'] for r in results),'total':len(results)},ensure_ascii=False,indent=2)+'\n')
sys.exit(0 if all(x['ok'] for x in results) else 1)
