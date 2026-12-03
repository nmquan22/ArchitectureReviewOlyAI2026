"""Build a SemEval edition reader from attributed Markdown and task metadata."""
from pathlib import Path
import html
import json
import re
import shutil
import markdown
from site_navigation import section_navigation, copy_navigation_assets


def build(root, year=2024):
    root = Path(root)
    edition = f'semeval{year}'
    out = root/'docs'
    destination = out/edition
    destination.mkdir(parents=True, exist_ok=True)
    assets = out/'assets'/edition
    assets.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((root/f'research/{edition}/tasks.json').read_text())
    figures = json.loads((root/f'research/{edition}/figures.json').read_text())
    for figure in figures:
        shutil.copyfile(root/figure['file'], assets/Path(figure['file']).name)
    for name in ['semeval2024.css', 'semeval2024.js']:
        shutil.copyfile(root/'web'/name, out/'assets'/name)
    copy_navigation_assets(root)

    source = (root/f'content/{edition}/README.md').read_text()
    source = source.replace(f'../../research/{edition}/figures/', f'../assets/{edition}/')
    source = source.replace(f'../../research/{edition}/important-blocks.ipynb',
        f'https://github.com/nmquan22/ArchitectureReviewOlyAI2026/blob/main/research/{edition}/important-blocks.ipynb')
    system_papers = 20 if year == 2024 else len({pid for item in metadata for pid in item['paper_ids']})
    md = markdown.Markdown(extensions=['tables', 'fenced_code', 'toc', 'sane_lists', 'attr_list'])
    rendered = md.convert(source)
    rendered = re.sub(r'(<h2 id="task-(\d+)"[^>]*>.*?)(?=<h2 |\Z)',
        lambda m: '<section class="task-review" data-task="'+m[2]+'">'+m[1]+'</section>',
        rendered, flags=re.S)
    rendered = re.sub(r'<img ([^>]+)>',
        lambda m:'<img '+m[1].rstrip('/ ')+' loading="lazy" decoding="async">', rendered)

    nav = ''.join(f'<a class="semeval-task-link" data-task="{item["number"]}" href="#task-{item["number"]}"><span>{item["number"]:02d}</span><div><strong>{html.escape(item["short_title"])}</strong><small>{html.escape(item["focus"])}</small></div></a>' for item in metadata)
    toc = '<a href="#main">Tổng quan &amp; thứ hạng</a>'+''.join(
        f'<a href="#task-{item["number"]}">{item["number"]:02d} · {html.escape(item["short_title"])}</a>'
        for item in metadata)+'<a href="#code-audit">Review code gốc</a><a href="#sources">Nguồn tham khảo</a>'
    page = f'''<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SemEval {year} · Winner, architecture và ablation · Olympic AI</title>
<meta name="description" content="Review đầy đủ {len(metadata)} task SemEval {year}: winner/runner-up, {len(figures)} hình paper, kiến trúc nâng dần, bảng experiment và khi nào đổi hướng.">
<meta name="color-scheme" content="light dark"><link rel="stylesheet" href="../assets/style.css"><link rel="stylesheet" href="../assets/section-navigation.css?v=vision-workshops-1"><link rel="stylesheet" href="../assets/semeval2024.css"><script defer src="../assets/semeval2024.js"></script></head>
<body class="semeval-reader"><a class="skip" href="#main">Đến nội dung</a><div id="overlay"></div>
<aside class="sidebar" id="sidebar"><a class="brand" href="../index.html"><span class="brand-icon">A</span><span>Architecture Review<small>OLYMPIC AI · 2026</small></span></a>
<div class="semeval-sidebar-label">SEMEVAL / {year}</div><label class="search-label" for="semeval-search">Tìm task hoặc kỹ thuật</label><input id="semeval-search" type="search" placeholder="BiLSTM, số, hierarchy…" autocomplete="off"><p id="semeval-search-status" role="status"></p>
<nav aria-label="Mục lục SemEval {year}">{nav}<a class="semeval-extra-link" href="#code-audit">Review code gốc</a><a class="semeval-extra-link" href="#sources">Paper &amp; nguồn hình</a></nav>
<div class="semeval-sidebar-note">{len(metadata)} task · {system_papers} system papers<br>{len(figures)} hình có nguồn và trang PDF<br>Đọc đầy đủ ngay trên trang.</div></aside>
<div class="page"><header class="topbar"><button id="menu-toggle" aria-controls="sidebar" aria-expanded="false">☰ Mục lục</button>{section_navigation('../', edition)}<div><a href="https://github.com/nmquan22/ArchitectureReviewOlyAI2026/tree/main/content/{edition}">GitHub ↗</a><button id="theme-toggle" aria-label="Đổi giao diện sáng tối">◐</button></div></header>
<div class="reading-layout"><main id="main"><div class="semeval-reader-tools"><span>RESEARCH → ARCHITECTURE → EXPERIMENT</span><button id="print-review">In / lưu PDF</button></div><article class="semeval-article">{rendered}</article><footer class="page-footer">Review nghiên cứu cho Olympic AI · Kết quả paper và kế hoạch ablation tự đề xuất được ghi riêng. Nguồn hình thuộc các tác giả; không có điểm benchmark tự chạy được gán cho code minh họa.</footer></main><aside class="page-toc semeval-toc"><div>ĐỌC NHANH</div><nav>{toc}</nav></aside></div></div>
<dialog id="figure-dialog" aria-labelledby="figure-title"><div class="figure-dialog-toolbar"><strong id="figure-title">Hình từ paper</strong><button id="close-figure" aria-label="Đóng hình phóng to">Đóng ×</button></div><div class="figure-dialog-canvas"><img id="expanded-figure" alt=""></div><p id="expanded-caption"></p></dialog></body></html>'''
    (destination/'index.html').write_text(page)
    (destination/'figures.json').write_text(json.dumps(figures, ensure_ascii=False, indent=2)+'\n')
    print(f'Built SemEval {year}: {len(metadata)} tasks, {len(figures)} original paper crops')


if __name__ == '__main__':
    import sys
    build(Path(__file__).resolve().parents[1], int(sys.argv[1]) if len(sys.argv) > 1 else 2024)
