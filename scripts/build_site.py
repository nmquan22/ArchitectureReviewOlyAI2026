"""Deterministic, offline static handbook builder. SVGs are original diagrams."""
from pathlib import Path
import html,json,re,shutil,textwrap
import markdown
from site_navigation import section_navigation, copy_navigation_assets
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs'
CAT=json.loads((ROOT/'content/catalog.json').read_text())
GUIDES=[dict(id='guide-'+str(i+1),track='guides',number=i+1,slug=p.stem,title=p.read_text().splitlines()[0][2:],group='Thực hành',priority='A',path=str(p.relative_to(ROOT))) for i,p in enumerate(sorted((ROOT/'content/guides').glob('*.md')))]
ITEMS=GUIDES+sorted(CAT,key=lambda x:(0 if x['track']=='vision' else 1,x['number']))
OUT.mkdir(exist_ok=True)
(OUT/'assets/diagrams').mkdir(parents=True,exist_ok=True)
(OUT/'examples').mkdir(exist_ok=True)

def diagram(item):
    nodes=item['nodes']; edges=item['edges']; n=len(nodes)
    indeg=[0]*n; adj=[[] for _ in nodes]; rank=[0]*n
    for a,b in edges:indeg[b]+=1;adj[a].append(b)
    queue=[i for i,d in enumerate(indeg) if not d]; seen=0
    while queue:
        a=queue.pop(0);seen+=1
        for b in adj[a]:
            rank[b]=max(rank[b],rank[a]+1);indeg[b]-=1
            if not indeg[b]:queue.append(b)
    if seen!=n:raise ValueError('Cyclic diagram '+item['id'])
    groups={r:[i for i in range(n) if rank[i]==r] for r in set(rank)}
    # Up to five horizontal nodes. Deeper architectures switch to top-down.
    horizontal=max(rank)<5
    bw,bh=210,72
    positions={}
    if horizontal:
        width=(max(rank)+1)*250+40;height=max(map(len,groups.values()))*110+92
        for r,ids in groups.items():
            for j,i in enumerate(ids):positions[i]=(30+r*250,(height-40-len(ids)*110)/2+j*110+42)
    else:
        width=max(540,max(map(len,groups.values()))*250+40);height=(max(rank)+1)*112+80
        for r,ids in groups.items():
            for j,i in enumerate(ids):positions[i]=((width-len(ids)*250)/2+j*250+20,64+r*112)
    title=html.escape(item['title']); color='#087f8c' if item['track']=='vision' else '#7c4bd0'
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc"><title id="title">{title}</title><desc id="desc">Sơ đồ tự vẽ cho {html.escape(item["id"])}. Mũi tên thể hiện luồng tensor hoặc supervision.</desc>',
    '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 Z" fill="#8798ad"/></marker></defs>',
    f'<rect width="{width}" height="{height}" rx="18" fill="#f5f8fc"/><text x="24" y="29" fill="{color}" font-family="sans-serif" font-size="14" font-weight="700">{item["id"].upper()} · TENSOR FLOW</text>']
    for a,b in edges:
        ax,ay=positions[a];bx,by=positions[b]
        if horizontal:
            sx,sy=ax+bw,ay+bh/2;ex,ey=bx,by+bh/2
            mid=(sx+ex)/2;d=f'M{sx},{sy} C{mid},{sy} {mid},{ey} {ex},{ey}'
        else:
            sx,sy=ax+bw/2,ay+bh;ex,ey=bx+bw/2,by
            if rank[b]-rank[a]>1:
                side=14 if ax<=width/2 else width-14
                d=f'M{sx},{sy} C{side},{sy+24} {side},{ey-24} {ex},{ey}'
            else:
                mid=(sy+ey)/2;d=f'M{sx},{sy} C{sx},{mid} {ex},{mid} {ex},{ey}'
        parts.append(f'<path d="{d}" fill="none" stroke="#8798ad" stroke-width="2" marker-end="url(#arrow)"/>')
    for i,label in enumerate(nodes):
        x,y=positions[i];lines=[]
        for l in label.split('|'):lines.extend(textwrap.wrap(l.strip(),29) or [''])
        if len(lines)>3:raise ValueError('Diagram text too long '+item['id']+': '+label)
        parts.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="12" fill="white" stroke="{color}" stroke-width="1.5"/>')
        for j,line in enumerate(lines):
            ty=y+bh/2+(j-(len(lines)-1)/2)*19+5
            parts.append(f'<text x="{x+bw/2}" y="{ty}" text-anchor="middle" fill="#1b2b43" font-family="sans-serif" font-size="14">{html.escape(line)}</text>')
    parts.append('</svg>')
    (OUT/f'assets/diagrams/{item["id"]}.svg').write_text(''.join(parts))

for item in CAT:diagram(item)
# Exact explanatory illustration, no external or generated stock image.
(OUT/'assets/segmentation-taxonomy.svg').write_text('''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 270" role="img" aria-labelledby="t"><title id="t">Cùng ảnh, semantic gộp class và instance giữ danh tính từng vật</title><rect width="900" height="270" rx="18" fill="#f5f8fc"/><g font-family="sans-serif" font-size="18" text-anchor="middle" fill="#1b2b43"><text x="150" y="35">Ảnh: hai vật cùng loại</text><text x="450" y="35">Semantic: cùng class</text><text x="750" y="35">Instance: hai ID riêng</text></g><g fill="#a4adba" stroke="#4f637c" stroke-width="3"><ellipse cx="125" cy="145" rx="60" ry="75"/><ellipse cx="190" cy="145" rx="55" ry="65"/></g><g fill="#087f8c"><ellipse cx="425" cy="145" rx="60" ry="75"/><ellipse cx="490" cy="145" rx="55" ry="65"/></g><ellipse cx="725" cy="145" rx="60" ry="75" fill="#7c4bd0"/><ellipse cx="790" cy="145" rx="55" ry="65" fill="#e69320"/><g font-family="sans-serif" font-size="16" text-anchor="middle" fill="#1b2b43"><text x="150" y="248">Object count = 2</text><text x="450" y="248">Class foreground = 1</text><text x="750" y="248">Instance IDs = 1, 2</text></g></svg>''')
for name in ('style.css','app.js'):
    shutil.copyfile(ROOT/'web'/name,OUT/'assets'/name)
(OUT/'.nojekyll').touch()
copy_navigation_assets(ROOT)

def href(i):return i['track']+'/'+i['slug']+'.html'
def linkpath(i,depth):return ('../'*depth)+href(i)
def sidebar(depth,current):
    prefix='../'*depth
    body=f'<a class="brand" href="{prefix}index.html"><span class="brand-icon">A</span><span>Architecture Review<small>OLYMPIC AI · 2026</small></span></a><label class="search-label" for="nav-search">Tìm chủ đề / cơ chế</label><input type="search" id="nav-search" placeholder="Ví dụ: CTC, DimABSA, PQ…" autocomplete="off"><div class="track-filters" role="group" aria-label="Lọc mảng"><button data-filter="all" class="active">Tất cả</button><button data-filter="vision">Vision</button><button data-filter="nlp">NLP</button></div><div id="search-status" role="status"></div><nav aria-label="Các chương">'
    for track,label in [('guides','BẮT ĐẦU & THỰC HÀNH'),('vision','VISION · 32 CHỦ ĐỀ'),('nlp','NLP · 32 CHỦ ĐỀ')]:
        body+=f'<section class="nav-group" data-track="{track}"><h2>{label}</h2>'
        for i in ITEMS:
            if i['track']!=track:continue
            cls=' current' if current==i['id'] else ''
            body+=f'<a class="nav-item{cls}" data-id="{i["id"]}" data-track="{track}" href="{linkpath(i,depth)}"><span class="nav-number">{i["number"]:02d}</span><span>{html.escape(i["title"])}</span><span class="done-dot" aria-hidden="true"></span></a>'
        body+='</section>'
    return body+'</nav><div class="nav-footer"><span id="progress-summary">0 / 64 đã học</span><progress id="progress-bar" max="64" value="0"></progress><button id="export-progress">Export tiến độ</button><label class="import-label">Import<input id="import-progress" type="file" accept="application/json"></label></div>'

def layout(title,body,depth=0,current='',toc='',pager=''):
    prefix='../'*depth
    return f'''<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="description" content="Ôn Vision và NLP từ baseline tới kiến trúc nâng cấp: động cơ, sơ đồ tensor, loss, metric và code thư viện từ đầu."><meta name="color-scheme" content="light dark"><title>{html.escape(title)} · Architecture Review</title><link rel="stylesheet" href="{prefix}assets/style.css"><link rel="stylesheet" href="{prefix}assets/section-navigation.css"><script src="{prefix}assets/search-data.js" defer></script><script src="{prefix}assets/app.js" defer></script></head>
<body data-chapter="{current}"><a class="skip" href="#main">Đến nội dung</a><div id="overlay"></div><aside class="sidebar" id="sidebar">{sidebar(depth,current)}</aside><div class="page"><header class="topbar"><button id="menu-toggle" aria-controls="sidebar" aria-expanded="false">☰ Mục lục</button>{section_navigation(prefix)}<div><a href="https://github.com/nmquan22/ArchitectureReviewOlyAI2026" target="_blank" rel="noopener">GitHub ↗</a><button id="theme-toggle" aria-label="Đổi giao diện sáng tối">◐</button></div></header><div class="reading-layout"><main id="main">{body}{pager}<footer class="page-footer">Nguyễn Minh Quân · Ôn Olympic AI 2026 · Nguồn được tra ngày 30/11/2026<br>Ví dụ kiểm tra API trên tensor tổng hợp; chất lượng thực nghiệm cần dữ liệu và evaluator của đề.</footer></main>{toc}</div></div></body></html>'''

for item in ITEMS:
    p=ROOT/item['path'];source=p.read_text()
    source=source.replace('../../docs/assets/','../assets/')
    source=re.sub(r'\.\./\.\./projects/([^/]+)/README\.md', r'../projects/\1.html', source)
    source=re.sub(r'\.\./\.\./projects/([^/]+)/practice\.ipynb', r'https://github.com/nmquan22/ArchitectureReviewOlyAI2026/blob/main/projects/\1/practice.ipynb', source)
    md=markdown.Markdown(extensions=['fenced_code','tables','toc','sane_lists'],extension_configs={'toc':{'permalink':False}})
    rendered=md.convert(source)
    if item['track']!='guides':
        code=(ROOT/item['example']).read_text();(OUT/'examples'/Path(item['example']).name).write_text(code)
        # Source and file links are explicit; tutorial is fully rendered inline.
        actions=f'<div class="chapter-actions"><span class="badge {item["track"]}">{item["track"].upper()} {item["number"]:02d} · Ưu tiên {item["priority"]}</span><button id="mark-done" data-id="{item["id"]}">Đánh dấu đã học</button><a href="../examples/{Path(item["example"]).name}" download>Tải .py ↓</a></div>'
    else:actions='<div class="chapter-actions"><span class="badge">HƯỚNG DẪN THỰC HÀNH</span></div>'
    idx=ITEMS.index(item);nav=[]
    if idx:nav.append(f'<a href="{linkpath(ITEMS[idx-1],1)}">← {html.escape(ITEMS[idx-1]["title"])}</a>')
    if idx+1<len(ITEMS):nav.append(f'<a href="{linkpath(ITEMS[idx+1],1)}">{html.escape(ITEMS[idx+1]["title"])} →</a>')
    pager='<nav class="pager" aria-label="Chương trước và sau">'+''.join(nav)+'</nav>'
    toc='<aside class="page-toc"><div>TRONG CHƯƠNG NÀY</div>'+md.toc+'<button id="print-page">In / lưu PDF</button></aside>'
    dest=OUT/href(item);dest.parent.mkdir(exist_ok=True)
    dest.write_text(layout(item['title'],actions+'<article>'+rendered+'</article>',1,item['id'],toc,pager))

cards=''
for track,name,subtitle in [('vision','Vision','Từ pixel tới object, mask và hành động.'),('nlp','NLP','Từ chuỗi token tới span, quan hệ và suy luận.')]:
    entries=[i for i in CAT if i['track']==track]
    cards+=f'<section class="track-card {track}"><div class="track-heading"><span class="eyebrow">32 CHỦ ĐỀ · {track.upper()}</span><h2>{name}</h2><p>{subtitle}</p></div><div class="chapter-list">'
    for i in entries:
        cards+=f'<a data-id="{i["id"]}" data-track="{track}" class="topic-card" href="{href(i)}"><span>{i["number"]:02d}</span><div><strong>{html.escape(i["title"])}</strong><small>{html.escape(i["group"])} · Ưu tiên {i["priority"]}</small></div><span class="done-dot"></span></a>'
    cards+='</div></section>'
guidecards=''.join(f'<a class="guide-card" href="{href(i)}"><small>0{i["number"]} / THỰC HÀNH</small><strong>{html.escape(i["title"])}</strong><span>Đọc hướng dẫn →</span></a>' for i in GUIDES)
body=f'''<section class="hero"><span class="eyebrow">SỔ TAY KIẾN TRÚC · OLYMPIC AI 2026</span><h1>Hiểu lý do.<br>Chọn đúng kiến trúc.<br><em>Thử nghiệm có bằng chứng.</em></h1><p>64 chủ đề Vision & NLP, học theo bước nâng cấp. Mỗi chương có hợp đồng dữ liệu, sơ đồ tensor, loss, metric, code thư viện và cách phân tích lỗi trong ngân sách 5 giờ.</p><div class="hero-actions"><a class="primary" href="{href(GUIDES[0])}">Bắt đầu lộ trình →</a><a id="resume-link" href="vision/01-classification-cnn.html">Đọc tiếp</a></div><div class="stats"><div><strong>32 + 32</strong><span>chủ đề có code</span></div><div><strong>64</strong><span>sơ đồ kiến trúc SVG</span></div><div><strong>5 giờ</strong><span>ngân sách để lựa chọn</span></div></div></section><div class="guides-grid">{guidecards}</div><section class="reading-note"><strong>Đọc để ra quyết định.</strong> Model sau không mặc định tốt hơn model trước. Mỗi nâng cấp cần gắn với một lỗi và được kiểm chứng bằng validation. Code mặc định khởi tạo từ đầu, không tải checkpoint.</section><div class="catalogue-header"><h2>Chọn một mảng để bắt đầu</h2><p>Tìm kiếm ở mục lục hỗ trợ cả nội dung từng bài. A: ưu tiên thực hành; B: hiểu sâu và chọn lọc thử nghiệm.</p></div><div class="tracks-grid">{cards}</div>'''
body='<section><h2>Projects thực hành</h2><p><a href="projects/index.html">Mở danh mục projects: dữ liệu, train, metric và notebook</a></p></section>'+body
body='<section style="padding:20px;border:2px solid #087f8c;border-radius:12px;margin-bottom:24px"><strong>Mới: CVv2 + NLPv2</strong><p>Các chương nghiên cứu đã lọc theo Olympic AI, nối tới projects thực hành.</p><a href="v2/index.html">Mở bản đọc v2</a></section>'+body
(OUT/'handbook.html').write_text(layout('64 chủ đề Vision & NLP',body))

# The study tab renders the current repository README, keeping the source as truth.
def readme_link(url):
    if re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:',url) or url.startswith(('#','//')):
        return url
    clean=url.split('#',1)[0]
    if clean.startswith('docs/'):
        return url[5:]
    match=re.fullmatch(r'content/semeval(202[456])/README.md',clean)
    if match:return f'semeval{match[1]}/index.html'
    if clean=='content/cvv2/README.md' or clean=='content/nlpv2/README.md':return 'v2/index.html'
    for item in ITEMS:
        if clean==item['path']:return href(item)
    if clean=='projects/README.md':return 'projects/index.html'
    if clean in ('projects/DATA.md','projects/COVERAGE.md'):return clean.replace('.md','.html')
    if re.fullmatch(r'projects/[^/]+/README.md',clean):return clean.replace('/README.md','.html')
    return 'https://github.com/nmquan22/ArchitectureReviewOlyAI2026/blob/main/'+url

readme_md=markdown.Markdown(extensions=['tables','fenced_code','toc','sane_lists'])
readme_html=readme_md.convert((ROOT/'README.md').read_text())
readme_html=re.sub(r'href="([^"]+)"',lambda m:'href="'+html.escape(readme_link(html.unescape(m[1])),quote=True)+'"',readme_html)
readme_intro='<div class="readme-intro"><p><strong>Ôn tập</strong> · Nội dung dưới đây được dựng trực tiếp từ README hiện tại của repo. <a href="handbook.html">Mở danh mục 64 bài</a> · <a href="v2/index.html">161 bài nghiên cứu</a> · <a href="projects/index.html">46 projects</a></p></div>'
readme_toc='<aside class="page-toc"><div>TRONG README</div>'+readme_md.toc+'</aside>'
(OUT/'index.html').write_text(layout('Ôn tập · README',readme_intro+'<article class="readme-index">'+readme_html+'</article>',toc=readme_toc))

from build_semeval import build as build_semeval
for edition_year in [2024,2025,2026]:
    build_semeval(ROOT,edition_year)
from build_workshops import build as build_workshops
build_workshops(ROOT)

# Pages can publish either main:/ or main:/docs. Keep the advertised URLs
# working in the repository-root configuration without duplicating the reader.
def root_entrypoint(target, destination, title):
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(f'''<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)} · Architecture Review</title>
<script>const destination=new URL({json.dumps(destination)},location.href);destination.search=location.search;destination.hash=location.hash;location.replace(destination.href);</script>
<meta http-equiv="refresh" content="0; url={html.escape(destination,quote=True)}"></head>
<body style="font-family:system-ui,sans-serif;max-width:720px;margin:10vh auto;padding:24px;line-height:1.8"><h1>{html.escape(title)}</h1><p><a href="{html.escape(destination,quote=True)}">Mở bài đọc đầy đủ →</a></p></body></html>''')

root_entrypoint(ROOT/'index.html','docs/','Ôn tập Olympic AI')
for edition_year in [2024,2025,2026]:
    root_entrypoint(ROOT/f'semeval{edition_year}/index.html',f'../docs/semeval{edition_year}/',f'SemEval {edition_year}')
root_entrypoint(ROOT/'workshops2026/index.html','../docs/workshops2026/','NLP Workshops 2026')
search=[]
for i in ITEMS:
    text=(ROOT/i['path']).read_text()
    search.append(dict(id=i['id'],title=i['title'],track=i['track'],path=href(i),text=text))
(OUT/'assets/search-data.js').write_text('window.HANDBOOK_SEARCH='+json.dumps(search,ensure_ascii=False)+';\n')
# A source catalogue the user can audit without opening the prose.
sources={s['url']:s['title'] for i in CAT for s in i['sources']}
(ROOT/'SOURCES.md').write_text('# Nguồn nghiên cứu\n\nTra cứu web ngày 30/11/2026. Ưu tiên paper gốc, implementation tác giả và tài liệu API chính thức. Các đề xuất ablation trong chương là phân tích của bộ ôn tập, chưa phải kết quả scratch đã đo.\n\n'+'\n'.join(f'- [{title}]({url})' for url,title in sorted(sources.items()))+'\n')
print(f'Built {len(CAT)} chapters, {len(GUIDES)} guides, {len(CAT)} diagrams; {len(sources)} unique sources.')
