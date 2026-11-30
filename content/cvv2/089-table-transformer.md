# Table structure recognition và canonical cell topology

> CVV2 · 089/100 · OCR and document structure

## Vấn đề nghiên cứu

Table extraction gồm nhiều bài: tìm bảng, nhận cấu trúc rows/columns/spanning cells, rồi gán text và chức năng header. Detect mỗi cell như bbox độc lập không bảo đảm grid nhất quán.

## Vì sao phương pháp tiếp theo xuất hiện?

Rule lines/OCR heuristics→Table Transformer trained với PubTables-1M canonicalized annotations. Canonicalization giải oversegmentation của header/spanning cells, làm target consistent trước khi model học. Table detection và structure recognition là hai models/tasks riêng trong hệ thống.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

DETR-style set prediction cho table objects/rows/columns/headers/spanning cells tùy model. Hungarian matching+class/box losses. Postprocessing rows×columns tạo cell grid, spanning cells merge vùng và OCR text được assign vào cells. Structure boxes được reconcile thành topology; cropped table coordinates phải map về page. Semantic cell function không suy từ box IoU alone.

```math
G=\operatorname{Canonicalize}(Rows,Cols,Spans,Headers),\quad Cells=Rows\times Cols\ \text{with span merges}
```

Oversegmentation ambiguity làm perfect visual boxes vẫn bị chấm sai nếu schema không nhất quán. GriTS đánh giá grid topology/location/content, khác chỉ detection mAP; TEDS cũng khác representation. Borderless/rotated tables và merged headers là stress tests. OCR text assignment là dependency khác structure detector.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Table structure recognition và canonical cell topology](../../docs/assets/papers-v2/cvv2-089.webp)

*Hình gốc · Figure 2 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2110.00061#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình ba tasks detection/structure/functional analysis phải đọc riêng. Rows/columns/spans cùng tạo table topology; pixel color chỉ minh họa labels chứ không mask output bắt buộc.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab grid intersection và merge span2columns, giữ topology rồi assign text toy; không là Table Transformer training.

Chạy: `python examples/cvv2/089-table-transformer.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
rows=[(0,20),(20,40)];cols=[(0,30),(30,60),(60,90)];cells=[]
for r,(y0,y1) in enumerate(rows):
 for c,(x0,x1) in enumerate(cols):cells.append((r,c,(x0,y0,x1,y1)))
span={'row':0,'cols':[0,1],'box':(0,0,60,20)}
kept=[x for x in cells if not (x[0]==0 and x[1] in span['cols'])]
assert len(kept)+1==5
print('canonical cells including merged header:',len(kept)+1)
```

## Câu hỏi và ablation cần tự trả lời

Evaluate detection và structure oracle-crop separately; compare canonicalized/noncanonical targets. Test OCR assignment with gold structure, merged cells và empty cells.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2110.00061)
- [PDF gốc](https://arxiv.org/pdf/2110.00061)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ocr](../../projects/cv-ocr/README.md) và chạy [notebook từng bước](../../projects/cv-ocr/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
