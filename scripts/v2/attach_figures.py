"""Insert reviewed primary-paper crops in authored chapters, preserving provenance."""
from pathlib import Path
import json,re
ROOT=Path(__file__).resolve().parents[2]
figs=json.loads((ROOT/'research/v2/figures.json').read_text())
for track in ['cvv2','nlpv2']:
 items=json.loads((ROOT/f'content/{track}/catalogue.json').read_text())
 for i in items:
  p=ROOT/f'content/{track}/{i["slug"]}.md'
  if not p.exists():continue
  f=figs[i['id']]; kind={'paper-figure':'Hình gốc','paper-table':'Bảng gốc','method-excerpt':'Đoạn trích phương pháp gốc'}.get(f['kind'],'Trích từ paper')
  block=f'''<!-- FIGURE_START -->
![{kind}: {i['title']}](../../{f['file']})

*{kind} · {f['figure']} · trang PDF {f['page']}. [Mở PDF nguồn]({f['source_pdf']}#page={f['page']}). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->'''
  s=p.read_text()
  s=re.sub(r'<!-- PAPER_FIGURE:[^>]+ -->',lambda _:block,s)
  s=re.sub(r'<!-- FIGURE_START -->.*?<!-- FIGURE_END -->',lambda _:block,s,flags=re.S)
  p.write_text(s)
 rows=['# '+track.upper()+f' — {len(items)} chương theo phạm vi Olympic AI','', 'Mỗi bài đi từ giới hạn của cách cũ tới cơ chế mới; có hình trích từ paper, phương trình, mini-lab và ablation. Các nhóm là bản đồ học, không phải xếp hạng độ mới hay độ khó.','']
 last=None
 for i in items:
  if last!=i['group']:rows+=['## '+i['group'],''];last=i['group']
  target=i['slug']+'.md'
  rows.append(f"- {i['number']:03d}. "+(f"[{i['title']}]({target})" if (ROOT/f'content/{track}'/target).exists() else i['title'])+f" — [nguồn]({i['paper']})")
 (ROOT/f'content/{track}/README.md').write_text('\n'.join(rows)+'\n')
