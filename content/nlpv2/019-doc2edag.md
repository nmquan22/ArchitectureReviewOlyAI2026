# Document event extraction với entity-based directed acyclic graphs

> NLPV2 · 019/100 · Structured information extraction

## Vấn đề nghiên cứu

Một announcement tài chính có nhiều records cùng event type, arguments rải nhiều câu và được dùng chung giữa records. Sentence-level event extraction thường làm mất hoặc gộp nhầm records.

## Vì sao phương pháp tiếp theo xuất hiện?

Pipeline NER + fill slots một record không xử lý được multi-record. Doc2EDAG biểu diễn records thành entity-based directed acyclic graph; mỗi path qua các fields tương ứng một record, shared prefixes giúp chia sẻ arguments.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Token encoder tìm entity mentions, pooling entity/sentence embeddings cung cấp document context. Event table định nghĩa thứ tự fields. Decoder mở rộng EDAG theo từng field, chọn entity hoặc null dựa path memory và event context. Một document có thể mở nhiều nhánh, không phải một softmax row duy nhất cho tất cả records.

```math
p(r|D)=\prod_{k=1}^{K}p(a_k|a_{<k},D,\mathrm{event}),\quad \mathcal R=\operatorname{Paths}(\mathrm{EDAG})
```

Field ordering là inductive bias có thể ảnh hưởng exposure error; early argument sai kéo cả branch. Exact record matching cần rule align predicted/gold records, không chỉ per-slot F1. Dataset financial domain có schema cụ thể; generalization sang event types mới không tự có. Lab chỉ biểu diễn shared-prefix DAG bằng trie.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Document event extraction với entity-based directed acyclic graphs](../../docs/assets/papers-v2/nlpv2-019.webp)

*Hình gốc · Figure 4 · trang PDF 6. [Mở PDF nguồn](https://arxiv.org/pdf/1904.07535#page=6). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo workflow entity extraction → document encoding → EDAG generation. Hình branches biểu diễn nhiều records, không phải các class cạnh độc lập.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab hai records dùng chung company nhưng khác person/amount; trie giữ hai paths thay vì union slots gây Cartesian product giả.

Chạy: `python examples/nlpv2/019-doc2edag.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
records=[('CompanyA','Alice','10M'),('CompanyA','Bob','20M')];root={}
for rec in records:
 node=root
 for arg in rec:node=node.setdefault(arg,{})
assert len(root['CompanyA'])==2
assert '20M' not in root['CompanyA']['Alice']
print('shared-prefix records:',root)
```

## Câu hỏi và ablation cần tự trả lời

Thay thứ tự fields, report record F1 và early-slot error; cho gold entities để tách extraction và record assembly. Tạo hai records share nhiều fields để kiểm tra duplicate/merge handling.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1904.07535)
- [PDF gốc](https://arxiv.org/pdf/1904.07535)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-relation](../../projects/nlp-relation/README.md) và chạy [notebook từng bước](../../projects/nlp-relation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
