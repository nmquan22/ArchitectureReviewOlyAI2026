"""Build the attributed 2026 small-model NLP workshop reader, offline."""
from pathlib import Path
import html
import json
import re
import shutil
import struct
import markdown
from site_navigation import section_navigation, copy_navigation_assets


def build(root):
    root = Path(root)
    edition = 'workshops2026'
    out = root / 'docs'
    destination = out / edition
    destination.mkdir(parents=True, exist_ok=True)
    assets = out / 'assets' / edition
    assets.mkdir(parents=True, exist_ok=True)
    research = root / 'research' / edition
    metadata = json.loads((research / 'workshops.json').read_text())
    figures = json.loads((research / 'figures.json').read_text())
    for figure in figures:
        shutil.copyfile(root / figure['file'], assets / figure['name'])
    for diagram in (research / 'diagrams').glob('*.svg'):
        shutil.copyfile(diagram, assets / diagram.name)
    for name in ['semeval2024.css', 'semeval2024.js', 'workshops2026.css']:
        shutil.copyfile(root / 'web' / name, out / 'assets' / name)
    copy_navigation_assets(root)
    source = (root / f'content/{edition}/README.md').read_text()
    for kind in ['figures', 'diagrams']:
        source = source.replace(f'../../research/{edition}/{kind}/', f'../assets/{edition}/')
    md = markdown.Markdown(extensions=['tables', 'fenced_code', 'toc', 'sane_lists', 'attr_list'])
    rendered = md.convert(source)
    rendered = re.sub(r'(<h2 id="workshop-(bea|wnut|vardial)"[^>]*>.*?)(?=<h2 |\Z)',
        lambda m: '<section class="task-review workshop-review" data-task="'+m[2]+'">'+m[1]+'</section>',
        rendered, flags=re.S)
    def image_tag(match):
        attrs = match[1].rstrip('/ ')
        name = Path(re.search(r'src="([^"]+)"', attrs)[1]).name
        if name.endswith('.png'):
            width, height = struct.unpack('>II', (assets/name).read_bytes()[16:24])
        else:
            width, height = 1050, 340
        return f'<img {attrs} width="{width}" height="{height}" loading="lazy" decoding="async">'
    rendered = re.sub(r'<img ([^>]+)>', image_tag, rendered)
    nav = ''.join(f'<a class="semeval-task-link" data-task="{item["id"]}" href="#workshop-{item["id"]}"><div><strong>{html.escape(item["title"])}</strong><small>{html.escape(item["focus"])}</small></div></a>' for item in metadata)
    toc = '<a href="#selection">Chọn bài thực hành</a>'
    for item in metadata:
        toc += f'<a href="#workshop-{item["id"]}">{html.escape(item["title"])}</a>'
        toc += f'<a class="toc-plan" href="#{item["id"]}-plan">Sổ ablation 5 giờ</a>'
    toc += '<a href="#code-audit">Review code gốc</a><a href="#neural-modules">Các class đầy đủ</a><a href="#experiment-log">Cách ghi experiment</a><a href="#sources">Nguồn tham khảo</a>'
    page = f'''<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NLP Workshops 2026 · Mô hình nhỏ và nâng cấp chi tiết · Olympic AI</title>
<meta name="description" content="BEA, W-NUT và VarDial 2026: 14 bước nâng cấp cụ thể, 6 hình paper, 3 sơ đồ scratch, code từng cell, experiment và quyết định trong 5 giờ.">
<meta name="color-scheme" content="light dark"><link rel="stylesheet" href="../assets/style.css"><link rel="stylesheet" href="../assets/section-navigation.css"><link rel="stylesheet" href="../assets/semeval2024.css"><link rel="stylesheet" href="../assets/workshops2026.css"><script defer src="../assets/semeval2024.js"></script></head>
<body class="semeval-reader workshop-reader" data-search-unit="workshop"><a class="skip" href="#main">Đến nội dung</a><div id="overlay"></div>
<aside class="sidebar" id="sidebar"><a class="brand" href="../index.html"><span class="brand-icon">A</span><span>Architecture Review<small>OLYMPIC AI · 2026</small></span></a>
<div class="semeval-sidebar-label">NLP WORKSHOPS / 2026</div><label class="search-label" for="semeval-search">Tìm workshop hoặc kỹ thuật</label><input id="semeval-search" type="search" placeholder="OOF, CharCNN, ERR, phương ngữ…" autocomplete="off"><p id="semeval-search-status" role="status"></p>
<nav aria-label="Mục lục workshops NLP 2026">{nav}<a class="semeval-extra-link" href="#code-audit">Review implementation gốc</a><a class="semeval-extra-link" href="#neural-modules">Code các module đầy đủ</a><a class="semeval-extra-link" href="#sources">Paper &amp; nguồn hình</a></nav>
<div class="semeval-sidebar-note">3 workshop · 14 bước có tên rõ ràng<br>6 crop paper · 3 sơ đồ tự vẽ<br>Mô hình nhỏ · train từ đầu<br>Nội dung tra ngày 03/12/2026</div></aside>
<div class="page"><header class="topbar"><button id="menu-toggle" aria-controls="sidebar" aria-expanded="false">☰ Mục lục</button>{section_navigation('../', edition)}<div><a href="https://github.com/nmquan22/ArchitectureReviewOlyAI2026/tree/main/content/{edition}">GitHub ↗</a><button id="theme-toggle" aria-label="Đổi giao diện sáng tối">◐</button></div></header>
<div class="reading-layout"><main id="main"><div class="semeval-reader-tools"><span>VẤN ĐỀ → THAY ĐỔI → ĐỐI CHỨNG → QUYẾT ĐỊNH</span><button id="print-review">In / lưu PDF</button></div><article class="semeval-article">{rendered}</article><footer class="page-footer">Review cho Olympic AI · Điểm paper và kế hoạch thực hành tự đề xuất được ghi riêng. Hình paper thuộc các tác giả; sơ đồ scratch và code minh họa do repo tự xây dựng.</footer></main><aside class="page-toc semeval-toc"><div>ĐỌC NHANH</div><nav>{toc}</nav></aside></div></div>
<dialog id="figure-dialog" aria-labelledby="figure-title"><div class="figure-dialog-toolbar"><strong id="figure-title">Architecture &amp; experiment</strong><button id="close-figure" aria-label="Đóng hình phóng to">Đóng ×</button></div><div class="figure-dialog-canvas"><img id="expanded-figure" alt=""></div><p id="expanded-caption"></p></dialog></body></html>'''
    (destination / 'index.html').write_text(page)
    (destination / 'figures.json').write_text(json.dumps(figures, ensure_ascii=False, indent=2)+'\n')
    print(f'Built NLP workshops 2026: {len(metadata)} venues, 14 detailed steps, {len(figures)} paper crops')


if __name__ == '__main__':
    build(Path(__file__).resolve().parents[1])
