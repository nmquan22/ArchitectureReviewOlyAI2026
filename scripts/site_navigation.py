"""Shared section navigation for all deterministic GitHub Pages readers."""
from pathlib import Path
import shutil,json

WORKSHOPS = [
    ('image-matching', 'Image Matching', 'Image Matching 2026'),
    ('ntire2026', 'NTIRE 2026', 'NTIRE 2026 Extended'),
    ('vand', 'VAND', 'VAND 2025–2026'),
    ('fgvc13', 'FGVC13', 'FGVC13 2026'),
    ('dg-ebf', 'DG-EBF', 'DG-EBF 2026'),
    ('pbvs2026', 'PBVS 2026', 'PBVS 2026'),
    ('xai4cv', 'XAI4CV', 'XAI4CV 2026'),
    ('datacv2026', 'DataCV 2026', 'DataCV 2026'),
]

SECTIONS = [('study', 'Ôn tập', 'index.html'),
            ('semeval2024', 'SemEval 2024', 'semeval2024/index.html'),
            ('semeval2025', 'SemEval 2025', 'semeval2025/index.html'),
            ('semeval2026', 'SemEval 2026', 'semeval2026/index.html')]
CATALOGUE = json.loads((Path(__file__).resolve().parents[1]/'content/workshops/catalogue.json').read_text())
SECTIONS += [(x['slug'], x['label'], f"workshops/{x['slug']}/index.html") for x in CATALOGUE]


def section_navigation(prefix='', current='study'):
    links = []
    menu = []
    for key, label, path in SECTIONS:
        selected = ' aria-current="page"' if key == current else ''
        links.append(f'<a href="{prefix}{path}"{selected}>{label}</a>')
        menu.append(f'<a href="{prefix}{path}" class="{"selected" if key == current else ""}">{label}</a>')
    return ('<div class="section-nav-shell" data-section-nav>'
            '<button type="button" class="section-nav-step" data-nav-step="-1" aria-label="Cuộn chuyên mục sang trái" hidden>‹</button>'
            '<nav class="section-navigation" aria-label="Chuyên mục">' + ''.join(links) + '</nav>'
            '<button type="button" class="section-nav-step" data-nav-step="1" aria-label="Cuộn chuyên mục sang phải" hidden>›</button>'
            '<button type="button" class="section-nav-picker" aria-label="Mở danh sách chuyên mục" aria-expanded="false" aria-controls="section-nav-menu" hidden>⌄</button>'
            '<div class="section-nav-menu" id="section-nav-menu" hidden><strong>Tất cả chuyên mục</strong>' + ''.join(menu) + '</div></div>'
            f'<script defer src="{prefix}assets/section-navigation.js"></script>')


def copy_navigation_assets(root):
    root = Path(root)
    (root/'docs/assets').mkdir(parents=True, exist_ok=True)
    for name in ('section-navigation.css', 'section-navigation.js'):
        shutil.copyfile(root/'web'/name, root/'docs/assets'/name)
