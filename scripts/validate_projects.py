"""Check all retained chapter/project links, notebooks, configs and honest scope metadata."""
import ast
import json
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parents[1]
projects = json.loads((ROOT/'projects/catalogue.json').read_text())
chapters = json.loads((ROOT/'content/catalog.json').read_text())
for track in ('cvv2','nlpv2'):
    chapters += json.loads((ROOT/f'content/{track}/catalogue.json').read_text())
ids = {c['id'] for c in chapters}
linked = [i for p in projects for i in p['chapters']]
assert len(linked) == len(set(linked)) and set(linked) == ids, 'Missing/duplicate project coverage'
for p in projects:
    folder = ROOT/'projects'/p['id']
    assert p['implementation_scope'] and p['benchmark']
    for config in folder.glob('*.json'):
        c = json.loads(config.read_text())
        assert c['task'] and c['select_metric']
    book = nbformat.read(folder/'practice.ipynb', as_version=4)
    nbformat.validate(book)
    assert len(book.cells) >= 10
    for cell in book.cells:
        if cell.cell_type == 'code':
            ast.parse(cell.source)
    assert (folder/'README.md').exists() and (ROOT/f'docs/projects/{p["id"]}.html').exists()
for path in (ROOT/'olympic').glob('*.py'):
    ast.parse(path.read_text())
selection = json.loads((ROOT/'research/olympic/selection.json').read_text())
assert selection['retained_chapters'] == len(chapters)
for removed in selection['removed']:
    assert not (ROOT/f'content/{removed["track"]}/{removed["slug"]}.md').exists()
    assert not (ROOT/f'docs/v2/{removed["track"]}/{removed["slug"]}.html').exists()
print(f'PASS: {len(projects)} projects; {len(chapters)} chapters mapped; all notebooks/configs parse; removed pages absent.')
