"""Render the attributed Vision and NLP reviews as complete offline HTML readers."""
from pathlib import Path
import html,json,re,shutil
from site_navigation import section_navigation,copy_navigation_assets

ROOT=Path(__file__).resolve().parents[1]

def build(root=ROOT):
 root=Path(root);base=root/'content/workshops';out=root/'docs/workshops';out.mkdir(parents=True,exist_ok=True)
 catalogue=json.loads((base/'catalogue.json').read_text());copy_navigation_assets(root)
 shutil.copyfile(root/'web/workshops.css',root/'docs/assets/workshops.css')
 for name in ['Vision_8_Workshops_Complete_Review_VI.pdf','00_Vision_Workshops_Reading_Map_VI.pdf','Vision_8_Workshops_Sources.csv','Vision_8_Workshops_Topics.csv']:
  shutil.copyfile(base/name,out/name)
 for item in catalogue:
  slug=item['slug'];d=json.loads((base/slug/'review.json').read_text());dest=out/slug;dest.mkdir(exist_ok=True)
  shutil.copytree(base/slug/'figures',dest/'figures',dirs_exist_ok=True)
  shutil.copyfile(base/slug/d['filename'],dest/d['filename'])
  for filename,label in d.get('downloads',[]):
   shutil.copyfile(base/slug/filename,dest/filename)
  def fmt(value):
   s=html.escape(str(value),quote=False)
   for tag in ['b','i','br','br/','/b','/i']:
    s=s.replace('&lt;'+tag+'&gt;','<'+tag+'>')
   s=re.sub(r'https?://[^\s<>]+',lambda m:'<a href="'+html.escape(html.unescape(m[0]).rstrip('.,;'),quote=True)+'" target="_blank" rel="noopener">'+m[0].rstrip('.,;')+'</a>'+m[0][len(m[0].rstrip('.,;')):],s)
   for key,(title,url) in d['sources'].items():
    s=s.replace('['+key+']','<a class="source-ref" href="'+html.escape(url,quote=True)+'" title="'+html.escape(title,quote=True)+'" target="_blank" rel="noopener">['+key+']</a>')
   return s
  def table(rows):return '<table><thead><tr>'+''.join('<th>'+fmt(c)+'</th>' for c in rows[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+fmt(c)+'</td>' for c in row)+'</tr>' for row in rows[1:])+'</tbody></table>'
  def figure(path,caption):return '<figure><img src="'+html.escape(path,quote=True)+'" alt="'+html.escape(re.sub('<[^>]+>','',caption),quote=True)+'" loading="lazy" decoding="async"><figcaption>'+fmt(caption)+'<span class="figure-hint">Bấm vào hình để phóng to · hình từ paper gốc</span></figcaption></figure>'
  def generic(pg,ident):
   body='<section class="workshop-context" id="'+ident+'"><p class="workshop-kicker">'+fmt(pg.get('tag','GHI CHÚ'))+'</p><h2>'+fmt(pg['title'])+'</h2>'
   if pg.get('sub'):body+='<p>'+fmt(pg['sub'])+'</p>'
   for node in pg['items']:
    kind,text=node[:2]
    if kind=='table':body+=table(text)
    elif kind=='fig':body+=figure(text,node[2])
    elif kind=='h':body+='<h3>'+fmt(text)+'</h3>'
    elif kind=='box':body+='<div class="decision-note">'+fmt(text)+'</div>'
    else:body+='<p>'+fmt(text)+'</p>'
   return body+'</section>'
  body='<h1>'+fmt(d['name'])+'</h1><p class="workshop-deck">'+fmt(d['subtitle'])+'</p>'
  body+='<div class="workshop-stats">'+''.join('<span>'+fmt(s)+'</span>' for s in d['stats'])+'</div>'
  collection='<a href="../Vision_8_Workshops_Complete_Review_VI.pdf">PDF gộp Vision · 133 trang</a>' if d.get('include_original_collection',True) else ''
  body+='<div class="workshop-downloads"><a href="'+d['filename']+'" download>Tải bản PDF ↓</a><a href="../index.html">Tất cả workshop</a>'+collection+'</div>'
  if d.get('downloads'):
   body+='<div class="workshop-downloads">'+''.join('<a href="'+html.escape(filename,quote=True)+'" download>'+html.escape(label)+'</a>' for filename,label in d['downloads'])+'</div>'
  body+='<blockquote>Nguồn đối chiếu đến '+d.get('review_date','03/12/2026')+'. Kết quả từ nguồn và đề xuất A0–A2 được ghi riêng; chưa train tái lập winner. Bản gốc có pretrained systems, các lab gợi ý cách rút nhỏ theo rules của kỳ thi.</blockquote>'
  for n,pg in enumerate(d['intro'],1):body+=generic(pg,f'intro-{n}')
  nav='';toc='<a href="#main">Tổng quan &amp; phạm vi</a>'
  for n,t in enumerate(d['topics'],1):
   nav+=f'<a class="semeval-task-link" data-task="{n}" href="#task-{n}"><span>{n:02}</span><div><strong>{fmt(t["title"])}</strong><small>{fmt(t["meta"])}</small></div></a>'
   toc+=f'<a href="#task-{n}">{n:02} · {fmt(t["title"])}</a>'
   body+=f'<section class="task-review" data-task="{n}"><p class="workshop-kicker">{fmt(t["tag"])}</p><h2 id="task-{n}">{fmt(t["title"])}</h2><p class="workshop-meta">{fmt(t["meta"])}</p>'
   body+='<div class="workshop-contract"><strong>Input → Output</strong><p>'+fmt(t['io'])+'</p></div><h3>Motivation</h3><p>'+fmt(t['why'])+'</p>'+table(t['evidence_table'])
   body+='<div class="workshop-methods"><div><h3>'+fmt(t['left_label'])+'</h3><p>'+fmt(t['left'])+'</p></div><div><h3>'+fmt(t['right_label'])+'</h3><p>'+fmt(t['right'])+'</p></div></div>'
   if t.get('figure'):body+=figure(t['figure'],t['caption'])
   for path,caption in t.get('figures',[]):body+=figure(path,caption)
   body+='<h3>Điều đáng học</h3><p>'+fmt(t['lesson'])+'</p><div class="decision-note"><strong>Giới hạn bằng chứng.</strong> '+fmt(t['evidence_note'])+'</div>'
   body+='<h3>'+fmt(t['lab_title'])+'</h3><p class="workshop-proposal">A0–A2 · Đề xuất thực hành chưa chạy</p>'+table([['Khối','Dữ liệu / model / loss']]+t['spec'])
   body+='<div class="architecture-ladder">'+''.join('<div class="architecture-stage"><span class="stage-id">'+html.escape(a.split(' · ')[0])+'</span><h4>'+fmt(a)+'</h4><p>'+fmt(b)+'</p></div>' for a,b in t['steps'])+'</div>'
   body+='<h3>Failure modes cần đo</h3><ul>'+''.join('<li>'+fmt(x)+'</li>' for x in t['fail'])+'</ul><div class="workshop-budget">'+fmt(t['budget'])+'</div><p class="workshop-note">'+fmt(t.get('note',''))+'</p></section>'
  for n,pg in enumerate(d.get('extra',[]),1):
   ident=f'extra-{n}';body+=generic(pg,ident);toc+=f'<a href="#{ident}">{fmt(pg["title"])}</a>'
  body+='<section id="sources"><h2>Nguồn tham khảo</h2><ol class="workshop-sources">'
  for key,(title,url) in d['sources'].items():body+='<li id="source-'+key+'"><strong>['+key+'] '+fmt(title)+'</strong><a href="'+html.escape(url,quote=True)+'" target="_blank" rel="noopener">'+html.escape(url)+'</a></li>'
  body+='</ol></section>';toc+='<a href="#sources">Paper, code &amp; nguồn hình</a>'
  page=f'''<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(d['name'])} · Workshop Reviews · Olympic AI</title><meta name="description" content="{len(d['topics'])} mục review {html.escape(d['name'],quote=True)}: motivation, architecture, hình paper gốc, evidence và A0–A2."><meta name="color-scheme" content="light dark"><link rel="stylesheet" href="../../assets/style.css"><link rel="stylesheet" href="../../assets/section-navigation.css?v=vision-workshops-1"><link rel="stylesheet" href="../../assets/semeval2024.css"><link rel="stylesheet" href="../../assets/workshops.css"><script defer src="../../assets/semeval2024.js"></script></head>
<body class="semeval-reader workshop-reader" data-review-unit="mục" style="--workshop-accent:{html.escape(d['color'],quote=True)}"><a class="skip" href="#main">Đến nội dung</a><div id="overlay"></div><aside class="sidebar" id="sidebar"><a class="brand" href="../../index.html"><span class="brand-icon">A</span><span>Architecture Review<small>OLYMPIC AI · 2026</small></span></a><div class="semeval-sidebar-label">{html.escape(item['label'].upper())}</div><label class="search-label" for="semeval-search">Tìm mục hoặc kỹ thuật</label><input id="semeval-search" type="search" placeholder="Tìm task, model hoặc kỹ thuật…" autocomplete="off"><p id="semeval-search-status" role="status"></p><nav aria-label="Mục lục {html.escape(item['label'],quote=True)}">{nav}<a class="semeval-extra-link" href="#sources">Paper &amp; nguồn hình</a><a class="semeval-extra-link" href="../index.html">Danh sách workshop</a></nav><div class="semeval-sidebar-note">{len(d['topics'])} mục đọc sâu · nội dung đầy đủ<br>Hình từ paper có thể phóng to<br>Lab A0–A2 chưa chạy</div></aside><div class="page"><header class="topbar"><button id="menu-toggle" aria-controls="sidebar" aria-expanded="false">☰ Mục lục</button>{section_navigation('../../',slug)}<div><a href="https://github.com/nmquan22/ArchitectureReviewOlyAI2026/tree/main/content/workshops/{slug}">GitHub ↗</a><button id="theme-toggle" aria-label="Đổi giao diện sáng tối">◐</button></div></header><div class="reading-layout"><main id="main"><div class="semeval-reader-tools"><span>CHALLENGE → MOTIVATION → ARCHITECTURE → EXPERIMENT</span><button id="print-review">In / lưu PDF</button></div><article class="semeval-article">{body}</article><footer class="page-footer">Biên soạn cho Nguyễn Minh Quân · Nguồn hình thuộc tác giả paper. Phân biệt rank chính thức, author-reported benchmark và đề xuất thực hành; không có kết quả tự train được gán cho review.</footer></main><aside class="page-toc semeval-toc"><div>ĐỌC NHANH</div><nav>{toc}</nav></aside></div></div><dialog id="figure-dialog" aria-labelledby="figure-title"><div class="figure-dialog-toolbar"><strong id="figure-title">Hình từ paper</strong><button id="close-figure" aria-label="Đóng hình phóng to">Đóng ×</button></div><div class="figure-dialog-canvas"><img id="expanded-figure" alt=""></div><p id="expanded-caption"></p></dialog></body></html>'''
  (dest/'index.html').write_text(page)
  (base/slug/'README.md').write_text('# '+d['name']+'\n\n[Đọc trên website](https://nmquan22.github.io/ArchitectureReviewOlyAI2026/workshops/'+slug+'/) · [PDF]('+d['filename']+') · [Nguồn biên soạn](review.json)\n\n'+body+'\n')
  alias=root/'workshops'/slug/'index.html';alias.parent.mkdir(parents=True,exist_ok=True)
  target=f'../../docs/workshops/{slug}/'
  alias.write_text('<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(d['name'])+'</title><script>const destination=new URL('+json.dumps(target)+',location.href);destination.search=location.search;destination.hash=location.hash;location.replace(destination.href);</script><meta http-equiv="refresh" content="0; url='+target+'"></head><body><a href="'+target+'">Mở bài đọc '+html.escape(d['name'])+'</a></body></html>\n')
 rows=''.join('<tr><td><a href="'+x['slug']+'/">'+html.escape(x['title'])+'</a></td><td>'+str(x['topics'])+'</td><td><a href="'+x['slug']+'/'+x['pdf']+'">PDF</a></td></tr>' for x in catalogue)
 (base/'README.md').write_text('# Workshop Vision và NLP\n\nNội dung đầy đủ, PDF và mục thực hành cho từng workshop. Nguồn biên soạn nằm trong review.json của từng workshop; Markdown và website được dựng offline bằng `python scripts/build_site.py`.\n\n'+ '\n'.join('- ['+x['title']+']('+x['slug']+'/README.md) · '+str(x['topics'])+' mục' for x in catalogue)+'\n\n[PDF gộp](Vision_8_Workshops_Complete_Review_VI.pdf) · [Bản đồ đọc](00_Vision_Workshops_Reading_Map_VI.pdf) · [Nguồn CSV](Vision_8_Workshops_Sources.csv)\n\nRankings, research benchmarks và A0–A2 chưa chạy được phân biệt trong mỗi mục. Không có model training mới trong bản review.\n')
 (out/'index.html').write_text('<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Vision & NLP Workshops · Olympic AI</title><link rel="stylesheet" href="../assets/style.css"><link rel="stylesheet" href="../assets/section-navigation.css?v=vision-workshops-1"><link rel="stylesheet" href="../assets/workshops.css"></head><body><div class="standalone-section-bar">'+section_navigation('../','')+'</div><main class="workshop-catalog"><h1>Vision & NLP Workshops</h1><p>Các bản review đầy đủ · Vision và NLP · Nguồn có ngày đối chiếu riêng trong từng bài.</p><p>Mỗi mục có input/output, metric, motivation, architecture, hình paper, giới hạn bằng chứng và A0–A2 chưa chạy.</p><div class="workshop-downloads"><a href="Vision_8_Workshops_Complete_Review_VI.pdf">PDF gộp Vision · 133 trang</a><a href="00_Vision_Workshops_Reading_Map_VI.pdf">Bản đồ đọc</a><a href="Vision_8_Workshops_Sources.csv">Danh sách nguồn CSV</a></div><table><thead><tr><th>Workshop</th><th>Mục đọc sâu</th><th>Tải</th></tr></thead><tbody>'+rows+'</tbody></table><p>DG-EBF và XAI4CV là review paper/benchmark; DataCV original tasks là inference-only. Chi tiết regime, evidence và scratch adaptation được ghi trong từng bài.</p></main></body></html>')
 print(f'Built {len(catalogue)} workshop readers / {sum(x["topics"] for x in catalogue)} sections')
if __name__=='__main__':build()
