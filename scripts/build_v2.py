"""Build the separate V2 reader; original chapter content/output is never rewritten."""
from pathlib import Path
import json,re,html,shutil
import markdown
from site_navigation import section_navigation, copy_navigation_assets
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'docs';V2=OUT/'v2';V2.mkdir(exist_ok=True)
items=sum([json.loads((ROOT/f'content/{t}/catalogue.json').read_text()) for t in ['cvv2','nlpv2']],[])
ready=[i for i in items if (ROOT/f'content/{i["track"]}/{i["slug"]}.md').exists()]
copy_navigation_assets(ROOT)
for n in ['v2.css','v2.js']:shutil.copyfile(ROOT/'web/v2'/n,OUT/'assets'/n)
def path(i):return i['track']+'/'+i['slug']+'.html'
def layout(title,body,depth=1,item=None,toc=''):
 prefix='../'*depth;vr='../' if depth==2 else '';nav=''
 for t in ['cvv2','nlpv2']:
  nav+=f'<details open><summary>{t.upper()} · {sum(x["track"]==t for x in items)} chủ đề</summary>'
  last=''
  for i in [x for x in items if x['track']==t]:
   if i['group']!=last:nav+=f'<h3>{html.escape(i["group"])}</h3>';last=i['group']
   if i in ready:nav+=f'<a data-id="{i["id"]}" class="navtopic {"current" if item and item["id"]==i["id"] else ""}" href="{vr}{path(i)}"><span>{i["number"]:03}</span>{html.escape(i["title"])}</a>'
  nav+='</details>'
 return f'''<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)} · Architecture Review v2</title><meta name="description" content="{len(items)} chủ đề CV/NLP nghiên cứu: động lực, cơ chế, hình paper, phương trình, mini-lab và ablation."><link rel="stylesheet" href="{prefix}assets/v2.css"><link rel="stylesheet" href="{prefix}assets/section-navigation.css?v=vision-workshops-1"><link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.22/dist/katex.min.css"><script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.22/dist/katex.min.js"></script><script defer src="{prefix}assets/v2-search.js"></script><script defer src="{prefix}assets/v2.js"></script></head><body data-vroot="{vr}"><a class="skip" href="#main">Đến nội dung</a><header><button id="menu" aria-label="Mở mục lục" aria-expanded="false">☰</button><a class="brand" href="{vr}index.html">Architecture Review <b>v2</b></a><div class="headerlinks">{section_navigation(prefix)}<a href="https://github.com/nmquan22/ArchitectureReviewOlyAI2026/tree/main">Source</a><button id="theme" aria-label="Đổi sáng tối">◐</button></div></header><aside id="sidebar"><label for="search">Tìm trong {len(items)} chủ đề</label><input id="search" type="search" placeholder="Cơ chế, phương trình, paper…" autocomplete="off"><p id="searchcount" aria-live="polite"></p><div id="searchresults"></div><nav id="chapternav">{nav}</nav></aside><div class="reader"><main id="main">{body}<footer>Nguồn chính: paper/implementation tác giả. Mini-lab tổng hợp kiểm tra cơ chế; không phải reproduction benchmark. Hình gốc ghi nguồn và trang ngay trong bài.</footer></main><aside class="toc">{toc}</aside></div><dialog id="figure-dialog"><button id="closefigure">Đóng hình</button><img alt="Hình từ paper phóng to"><p></p></dialog></body></html>'''
for i in ready:
 source=(ROOT/f'content/{i["track"]}/{i["slug"]}.md').read_text().replace('../../docs/assets/','../../assets/')
 source=re.sub(r'\.\./\.\./projects/([^/]+)/README\.md', r'../../projects/\1.html', source)
 source=re.sub(r'\.\./\.\./projects/([^/]+)/practice\.ipynb', r'https://github.com/nmquan22/ArchitectureReviewOlyAI2026/blob/main/projects/\1/practice.ipynb', source)
 # Preserve TeX verbatim; Markdown must not eat underscores or backslashes.
 eqs=[]
 def eq(m):eqs.append(m.group(1));return f'\n\nV2MATHPLACEHOLDER{len(eqs)-1}END\n\n'
 source=re.sub(r'```math\n(.*?)\n```',eq,source,flags=re.S)
 md=markdown.Markdown(extensions=['tables','fenced_code','toc','sane_lists'])
 rendered=md.convert(source)
 for n,e in enumerate(eqs):rendered=rendered.replace(f'<p>V2MATHPLACEHOLDER{n}END</p>',f'<div class="math" data-tex="{html.escape(e,quote=True)}"><code>{html.escape(e)}</code></div>')
 neighbors=[x for x in ready if x['track']==i['track']];idx=neighbors.index(i);pager=''
 if idx:pager+=f'<a href="{neighbors[idx-1]["slug"]}.html">Bài trước: {html.escape(neighbors[idx-1]["title"])}</a>'
 if idx+1<len(neighbors):pager+=f'<a href="{neighbors[idx+1]["slug"]}.html">Bài tiếp: {html.escape(neighbors[idx+1]["title"])}</a>'
 ex=ROOT/f'examples/{i["track"]}/{i["slug"]}.py';dest=V2/'examples'/i['track'];dest.mkdir(parents=True,exist_ok=True);shutil.copyfile(ex,dest/ex.name)
 controls=f'<div class="controls"><span>{i["track"].upper()} / {i["number"]:03}</span><button id="done" data-id="{i["id"]}">Đánh dấu đã đọc</button><a download href="../examples/{i["track"]}/{ex.name}">Tải mini-lab .py</a></div>'
 p=V2/path(i);p.parent.mkdir(exist_ok=True);p.write_text(layout(i['title'],controls+'<article>'+rendered+'</article><nav class="pager">'+pager+'</nav>',2,i,md.toc+'<button id="print">In / lưu PDF</button>'))
body=f'''<section class="hero"><p class="eyebrow">CVv2 · NLPv2 / RESEARCH ATLAS</p><h1>Đi xa hơn<br>kiến trúc quen thuộc.</h1><p>{len(items)} chủ đề theo các họ vấn đề nghiên cứu. Hiểu cách biểu diễn, thông tin được trao đổi, objective và giới hạn trước khi chọn một mô hình.</p><div class="numbers"><span><b>{sum(i["track"]=="cvv2" for i in items)}</b> CVv2</span><span><b>{sum(i["track"]=="nlpv2" for i in items)}</b> NLPv2</span><span><b>20</b> họ vấn đề</span></div><p id="progress" aria-live="polite"></p></section><section class="note">Mỗi bài có hình cắt từ nguồn gốc và hướng dẫn đọc hình, phương trình, lab cơ chế và ablation. Các bước phát triển là quan hệ giải quyết hạn chế, không phải khẳng định model sau luôn tốt hơn. <a href="../index.html">Các phần cũ vẫn ở bản gốc.</a></section>'''
body='<section class="note"><a href="../projects/index.html">Projects thực hành trên dữ liệu thật</a></section>'+body
for t in ['cvv2','nlpv2']:
 body+=f'<section class="track"><h2>{t.upper()}</h2>'
 for group in dict.fromkeys(i['group'] for i in items if i['track']==t):
  body+=f'<details class="group" open><summary>{html.escape(group)}</summary><div class="cards">'
  for i in [x for x in items if x['track']==t and x['group']==group]:
   if i in ready:body+=f'<a class="card" data-id="{i["id"]}" href="{path(i)}"><small>{t.upper()} {i["number"]:03}</small><strong>{html.escape(i["title"])}</strong></a>'
   else:body+=f'<div class="card pending"><small>{t.upper()} {i["number"]:03} · ĐANG BIÊN SOẠN</small><strong>{html.escape(i["title"])}</strong></div>'
  body+='</div></details>'
 body+='</section>'
(V2/'index.html').write_text(layout(f'{len(items)} chương nghiên cứu Olympic AI',body))
search=[]
for i in ready:search.append(dict(id=i['id'],title=i['title'],group=i['group'],path=path(i),text=(ROOT/f'content/{i["track"]}/{i["slug"]}.md').read_text()))
(OUT/'assets/v2-search.js').write_text('window.V2_SEARCH='+json.dumps(search,ensure_ascii=False)+';\n')
print('V2 reader built:',len(ready),'authored chapters')
