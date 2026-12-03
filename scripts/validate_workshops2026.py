"""Validate workshop coverage, attributed crops, inline code and navigation."""
from pathlib import Path
from html.parser import HTMLParser
import ast
import hashlib
import json
import re
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
source = (ROOT/'content/workshops2026/README.md').read_text()
research = ROOT/'research/workshops2026'
workshops = json.loads((research/'workshops.json').read_text())
assert {w['id'] for w in workshops} == {'bea', 'wnut', 'vardial'}
assert all(w['date'].startswith('2026-') for w in workshops)
assert not re.search(r'\bA[0-9]\b', source.replace('A0/A1', ''))
for w in workshops:
    section = source.split('{#workshop-'+w['id']+'}', 1)[1].split('\n## ', 1)[0]
    assert len(re.findall(r'^### Bước \d+ — .+', section, re.M)) == w['proposed_steps']
    assert f'{{#{w["id"]}-plan}}' in section
    for pid in w['paper_ids']:
        assert f'https://aclanthology.org/{pid}/' in section
papers = json.loads((research/'papers.json').read_text())
assert all(p['year'] == 2026 and 'abstract' not in p for p in papers)
figures = json.loads((research/'figures.json').read_text())
assert len(figures) == 6
for f in figures:
    original = ROOT/f['file']
    assert hashlib.sha256(original.read_bytes()).hexdigest() == f['sha256']
    assert original.read_bytes() == (ROOT/'docs/assets/workshops2026'/f['name']).read_bytes()
    assert f['page'] > 0 and len(f['crop']) == 4 and len(f['source_pdf_sha256']) == 64
    assert f'{f["source_pdf"]}#page={f["page"]}' in source
for name in ['bea', 'wnut', 'vardial']:
    path = research/'diagrams'/f'{name}.svg'
    ET.parse(path)
    assert path.read_bytes() == (ROOT/'docs/assets/workshops2026'/path.name).read_bytes()
for audit in json.loads((research/'code-audit.json').read_text()):
    assert len(audit['commit_sha']) == len(audit['blob_sha']) == 40
    assert audit['commit_sha'] in audit['url'] and audit['url'] in source
for code in re.findall(r'```python\n(.*?)\n```', source, re.S):
    ast.parse(code)
module = (ROOT/'examples/workshops2026/neural.py').read_text()
for node in ast.parse(module).body:
    if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
        start = min([node.lineno]+[d.lineno for d in getattr(node, 'decorator_list', [])])
        exact = '\n'.join(module.splitlines()[start-1:node.end_lineno])
        assert exact in source, f'Inline module drift: {node.name}'

class Page(HTMLParser):
    def __init__(self, text):
        super().__init__(); self.tags=[]; self.ids=[]; self.feed(text)
    def handle_starttag(self, tag, attrs):
        attrs=dict(attrs); self.tags.append((tag,attrs))
        if attrs.get('id'): self.ids.append(attrs['id'])

text = (ROOT/'docs/workshops2026/index.html').read_text()
page = Page(text)
assert len(page.ids) == len(set(page.ids))
assert sum(tag == 'h1' for tag, _ in page.tags) == 1
assert sum(tag == 'section' and 'workshop-review' in a.get('class','') for tag,a in page.tags) == 3
assert sum(tag == 'img' and a.get('id') != 'expanded-figure' for tag,a in page.tags) == 9
assert [a for tag,a in page.tags if a.get('aria-current') == 'page'][0]['href'] == '../workshops2026/index.html'
assert 'destination.hash=location.hash' in (ROOT/'workshops2026/index.html').read_text()
for path in (ROOT/'docs').rglob('*.html'):
    assert 'workshops2026/index.html' in path.read_text(), f'Missing workshop tab: {path}'
print('PASS: 3 venues, 14 descriptive upgrades, 6 attributed crops, 3 SVGs, pinned code audits, inline modules and workshop route.')
