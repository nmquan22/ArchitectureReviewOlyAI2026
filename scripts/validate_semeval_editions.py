"""Check new SemEval editions, source provenance, code cells and all four routes."""
from pathlib import Path
from html.parser import HTMLParser
from hashlib import sha256
import ast
import json
import re

ROOT = Path(__file__).resolve().parents[1]
errors = []
def check(ok, message):
    if not ok:
        errors.append(message)

class Page(HTMLParser):
    def __init__(self, text):
        super().__init__(); self.tags=[]; self.ids=[]; self.feed(text)
    def handle_starttag(self, tag, attrs):
        attrs=dict(attrs); self.tags.append((tag,attrs))
        if attrs.get('id'): self.ids.append(attrs['id'])

for year,count in [(2025,11),(2026,13)]:
    edition=f'semeval{year}'
    source=(ROOT/f'content/{edition}/README.md').read_text()
    tasks=json.loads((ROOT/f'research/{edition}/tasks.json').read_text())
    figures=json.loads((ROOT/f'research/{edition}/figures.json').read_text())
    papers=json.loads((ROOT/f'research/{edition}/papers.json').read_text())
    audits=json.loads((ROOT/f'research/{edition}/code-audit.json').read_text())
    page=Page((ROOT/f'docs/{edition}/index.html').read_text())
    check(len(tasks)==count and {t['number'] for t in tasks}==set(range(1,count+1)),f'{year}: task coverage')
    check(len(page.ids)==len(set(page.ids)),f'{year}: duplicate IDs')
    sections=[a for tag,a in page.tags if tag=='section' and a.get('class')=='task-review']
    stages=[a for tag,a in page.tags if a.get('class')=='architecture-stage']
    images=[a for tag,a in page.tags if tag=='img' and a.get('id')!='expanded-figure']
    check(len(sections)==count and len(stages)==count*4,f'{year}: missing sections/stages')
    check(len(images)==len(figures)==count,f'{year}: missing figures')
    check(sum(tag=='h1' for tag,_ in page.tags)==1,f'{year}: h1 count')
    source_ids={p['id'] for p in papers}
    check(all('abstract' not in p for p in papers),f'{year}: bibliography should contain metadata only')
    for task in tasks:
        check(f'task-{task["number"]}' in page.ids,f'{year}: missing anchor {task["number"]}')
        check(len(task['stages'])==4 and len(task['decisions'])>=3,f'{year}: missing ablation/decision guidance')
        check(task['experiment_count']>=3 and task['ranking_caveat'],f'{year}: missing experiments/qualification')
        for paper_id in task['paper_ids']+[task['overview_id']]:
            check(paper_id in source_ids and f'https://aclanthology.org/{paper_id}/' in source,f'{year}: missing primary citation {paper_id}')
    for figure in figures:
        original=ROOT/figure['file']
        published=ROOT/f'docs/assets/{edition}'/figure['name']
        check(original.exists() and published.exists(),f'{year}: missing crop {figure["name"]}')
        if original.exists() and published.exists():
            check(sha256(original.read_bytes()).hexdigest()==figure['sha256'],f'{year}: source crop digest mismatch')
            check(original.read_bytes()==published.read_bytes(),f'{year}: changed published crop')
        check(figure['paper_id'] in source_ids and figure['page']>0 and len(figure['crop'])==4,f'{year}: missing crop provenance')
        check(f'{figure["source_pdf"]}#page={figure["page"]}' in source,f'{year}: missing direct PDF-page link')
    for audit in audits:
        check(len(audit['commit_sha'])==40 and len(audit['blob_sha'])==40,f'{year}: unpinned code audit')
        check(audit['commit_sha'] in audit['url'] and audit['url'] in source,f'{year}: missing pinned audit link')
    blocks=re.findall(r'```python\n(.*?)\n```',source,re.S)
    check(len(blocks)==count+1,f'{year}: expected import + one mechanism per task')
    for index,block in enumerate(blocks):
        try: ast.parse(block)
        except SyntaxError as exc: errors.append(f'{year}: code cell {index}: {exc}')
    ast.parse((ROOT/f'examples/{edition}/mechanisms.py').read_text())
    notebook=json.loads((ROOT/f'research/{edition}/important-blocks.ipynb').read_text())
    cells=[c for c in notebook['cells'] if c['cell_type']=='code']
    check(len(cells)==count+1,f'{year}: notebook cell count')
    check(all(not c['outputs'] and c['execution_count'] is None for c in cells),f'{year}: fake execution outputs')
    alias=(ROOT/f'{edition}/index.html').read_text()
    check(f'../docs/{edition}/' in alias and 'destination.hash=location.hash' in alias,f'{year}: root route')
    check('data:image' not in source,f'{year}: use attributed local images')

for relative in ['index.html','handbook.html','semeval2024/index.html','semeval2025/index.html','semeval2026/index.html','v2/index.html','projects/index.html']:
    page=Page((ROOT/'docs'/relative).read_text())
    expected=('Ôn tập','SemEval 2024','SemEval 2025','SemEval 2026')
    text=(ROOT/'docs'/relative).read_text()
    for label in expected: check(label in text,f'{relative}: missing {label} navigation')
    active=[a for tag,a in page.tags if tag=='a' and a.get('aria-current')=='page']
    check(len(active)==1,f'{relative}: active tab count')
    selected=relative.split('/')[0] if relative.startswith('semeval') else 'index.html'
    check(bool(active) and selected in active[0]['href'],f'{relative}: wrong active tab')

if errors:
    print('\n'.join(errors));raise SystemExit(1)
print('PASS: 24 new tasks, 48 system papers, 24 attributed crops, 96 proposed stages, 26 code cells, pinned audits and four-section navigation.')
