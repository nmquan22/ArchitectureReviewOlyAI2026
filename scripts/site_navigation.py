"""Shared section navigation for all deterministic GitHub Pages readers."""
from pathlib import Path
import shutil


def section_navigation(prefix='', current='study'):
    items = [('study', 'Ôn tập', 'index.html'),
             ('semeval2024', 'SemEval 2024', 'semeval2024/index.html'),
             ('semeval2025', 'SemEval 2025', 'semeval2025/index.html'),
             ('semeval2026', 'SemEval 2026', 'semeval2026/index.html'),
             ('workshops2026', 'Workshops NLP 2026', 'workshops2026/index.html')]
    links = []
    for key, label, path in items:
        selected = ' aria-current="page"' if key == current else ''
        links.append(f'<a href="{prefix}{path}"{selected}>{label}</a>')
    return '<nav class="section-navigation" aria-label="Chuyên mục">' + ''.join(links) + '</nav>'


def copy_navigation_assets(root):
    root = Path(root)
    (root/'docs/assets').mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root/'web/section-navigation.css', root/'docs/assets/section-navigation.css')
