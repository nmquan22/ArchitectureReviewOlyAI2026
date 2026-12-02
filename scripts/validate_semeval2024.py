"""Validate the SemEval editorial contract, figures, code and section routes."""
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
import ast
import json
import re

ROOT=Path(__file__).resolve().parents[1]
errors=[]
def check(condition, message):
    if not condition:errors.append(message)

class Page(HTMLParser):
    def __init__(self, text):
        super().__init__();self.ids=[];self.tags=[];self.text=[];self.feed(text)
    def handle_starttag(self, tag, attrs):
        a=dict(attrs);self.tags.append((tag,a))
        if a.get('id'):self.ids.append(a['id'])
    def handle_data(self,data):self.text.append(data)

source=(ROOT/'content/semeval2024/README.md').read_text()
tasks=json.loads((ROOT/'research/semeval2024/tasks.json').read_text())
figures=json.loads((ROOT/'research/semeval2024/figures.json').read_text())
page=Page((ROOT/'docs/semeval2024/index.html').read_text())
check({t['number'] for t in tasks}==set(range(1,11)),'Expected exactly 10 task IDs')
check(len(page.ids)==len(set(page.ids)),'Duplicate HTML IDs')
check(len([1 for tag,_ in page.tags if tag=='h1'])==1,'Expected one h1')
check(len([1 for tag,a in page.tags if tag=='section' and 'task-review' in a.get('class','')])==10,'Expected 10 complete task sections')
check(len([1 for _,a in page.tags if a.get('class')=='architecture-stage'])==40,'Expected 40 architecture stages')
for task in tasks:
    n=task['number']
    check(f'task-{n}' in page.ids,f'Missing task anchor {n}')
    check(len(task['stages'])==4,f'Task {n}: expected four proposed stages')
    check(len(task['decisions'])>=3,f'Task {n}: missing change-of-direction decisions')
    check(bool(task['contract']) and bool(task['example']),f'Task {n}: missing contract/example')
expected_papers={114,13,184,185,81,226,247,262,255,144,191,52,141,76,102,238,31,234,48,93}
found={int(x) for x in re.findall(r'2024\.semeval-1\.(\d+)',source)}
check(expected_papers<=found,'Missing top-solution primary paper links')
check(len(figures)==13,'Expected 13 original figure crops')
images=[a for tag,a in page.tags if tag=='img' and a.get('id')!='expanded-figure']
check(len(images)==13,'Expected 13 inline figures')
for f in figures:
    path=ROOT/f['file'];published=ROOT/'docs/assets/semeval2024'/path.name
    check(path.exists() and published.exists(),'Missing figure '+f['name'])
    if path.exists() and published.exists():
        check(sha256(path.read_bytes()).hexdigest()==f['sha256'],'Source crop digest changed '+f['name'])
        check(path.read_bytes()==published.read_bytes(),'Published crop differs '+f['name'])
    check(f['page']>=1 and f['source_pdf'].endswith('.pdf'),'Missing figure provenance '+f['name'])
    check('source_pdf' in f and 'url' in f,'Missing source reference '+f['name'])
check(all(a.get('alt') and a.get('loading')=='lazy' for a in images),'Images need alt and lazy loading')
code=re.findall(r'```python\n(.*?)\n```',source,re.S)
for number,block in enumerate(code):
    try:ast.parse(block)
    except SyntaxError as exc:errors.append(f'Code block {number}: {exc}')
ast.parse((ROOT/'examples/semeval2024/mechanisms.py').read_text())
nb=json.loads((ROOT/'research/semeval2024/important-blocks.ipynb').read_text())
check(len([c for c in nb['cells'] if c['cell_type']=='code'])==10,'Missing original educational notebook blocks')
for file,prefix in [('index.html',''),('handbook.html',''),('semeval2024/index.html','../'),('v2/index.html','../'),('projects/index.html','../')]:
    p=Page((ROOT/'docs'/file).read_text())
    links=[a for tag,a in p.tags if tag=='a']
    check(any(a.get('href')==prefix+'index.html' for a in links),f'{file}: missing study link')
    check(any(a.get('href')==prefix+'semeval2024/index.html' for a in links),f'{file}: missing SemEval link')
    active=[a for a in links if a.get('aria-current')=='page']
    expected=prefix+('semeval2024/index.html' if file.startswith('semeval') else 'index.html')
    check(len(active)==1 and active[0].get('href')==expected,f'{file}: wrong active tab')
readme=(ROOT/'README.md').read_text()
check('https://nmquan22.github.io/ArchitectureReviewOlyAI2026/semeval2024/' in readme,'README lacks direct Pages link')
study=Page((ROOT/'docs/index.html').read_text())
plain=' '.join(study.text)
for heading in re.findall(r'^#{1,2} (.+)$',readme,re.M):
    check(heading in plain,'Study view missing README heading: '+heading)
check('Khi nào nên đổi hướng?' in plain or source.count('### Khi nào nên đổi hướng?')==10,'Missing decision tables')
check('data:image' not in source,'Use local attributed images, not embedded base64')
for entry,destination in [('index.html','docs/'),('semeval2024/index.html','../docs/semeval2024/')]:
    text=(ROOT/entry).read_text()
    check('location.replace(destination.href)' in text and destination in text,f'{entry}: missing root Pages route')
if errors:
    print('\n'.join(errors));raise SystemExit(1)
print(f'PASS: 10 tasks; 20 top-solution papers; 13 attributed figures; 40 proposed stages; {len(code)} syntax-checked Python blocks; README and section navigation.')
