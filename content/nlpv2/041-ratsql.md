# Text-to-SQL qua relation-aware schema encoding

> NLPV2 · 041/100 · Programs, tables and numerical reasoning

## Vấn đề nghiên cứu

Text-to-SQL cần nối question với schema có table/column names, foreign keys và value references; plain concat encoder khó suy đúng joins trên databases chưa thấy.

## Vì sao phương pháp tiếp theo xuất hiện?

Seq2seq schema serialization→RAT-SQL relation-aware self-attention. Attention logits/values có embeddings cho quan hệ token–schema và schema–schema; explicit schema linking đưa cấu trúc DB vào encoder, tree decoder tạo SQL AST.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Nodes gồm question tokens, columns và tables. Relation types bao gồm same-table, primary/foreign key, question-column name/value matches. Attention thêm pair-specific key/value relation vectors. Decoder grammar-constrained xây SQL tree và pointer chọn schema items; DB schema thay đổi mà output vocabulary names không cố định.

```math
e_{ij}=q_i^T(k_j+r^K_{ij})/\sqrt d,\quad z_i=\sum_j\alpha_{ij}(v_j+r^V_{ij})
```

Schema linking sai gây join errors ngay từ input. Question content/value leakage và database split cần giữ official Spider-style protocol. Exact SQL match khác execution accuracy vì equivalent queries và spurious programs. Lab relation-aware attention one head, không full AST decoder.

<!-- OWN_FLOW_START -->
## Sơ đồ cơ chế để đối chiếu

![Sơ đồ giải thích tự vẽ: Text-to-SQL qua relation-aware schema encoding](../../docs/assets/flows-v2/nlpv2-041.svg)

*Sơ đồ giải thích tự vẽ từ cơ chế trong bài. Các nhánh train/inference cần đọc cùng phần mô tả và hình paper phía dưới.*
<!-- OWN_FLOW_END -->

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Text-to-SQL qua relation-aware schema encoding](../../docs/assets/papers-v2/nlpv2-041.webp)

*Hình gốc · Figure 3 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/1911.04942#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình RAT layer và các relation labels thể hiện schema-question graph; edge types tác động attention chứ không chỉ nối text foreign-key vào prompt.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab relation embeddings trên edges và kiểm tra attention/value shape.

Chạy: `python examples/nlpv2/041-ratsql.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
n,d=6,16;x=torch.randn(n,d);rel=torch.randint(0,5,(n,n));rk=nn.Embedding(5,d);rv=nn.Embedding(5,d)
q,k,v=nn.Linear(d,d)(x),nn.Linear(d,d)(x),nn.Linear(d,d)(x)
a=torch.einsum('id,ijd->ij',q,k[None]+rk(rel))/d**.5;a=a.softmax(-1)
y=(a[:,:,None]*(v[None]+rv(rel))).sum(1)
assert y.shape==(n,d)
print('relation-aware schema features:',tuple(y.shape))
```

## Câu hỏi và ablation cần tự trả lời

Ablate name links/value links/foreign keys riêng; report unseen-schema errors theo joins/aggregation/nesting. So exact match và execution trên test suites để loại spurious SQL.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1911.04942)
- [PDF gốc](https://arxiv.org/pdf/1911.04942)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
