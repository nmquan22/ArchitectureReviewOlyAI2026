# Visually rich document retrieval không phụ thuộc OCR text-only

> NLPV2 · 099/100 · Language science and grounded evaluation

## Vấn đề nghiên cứu

PDF retrieval text-only bỏ qua charts, tables và layout. OCR errors có thể làm trang chứa thông tin đúng không match query dù evidence vẫn rõ trong ảnh.

## Vì sao phương pháp tiếp theo xuất hiện?

ColPali đưa page image qua vision-language model rồi tạo multi-vector representation, dùng late interaction với query tokens. Đây là visual retriever, khác mô hình tự đọc trang và sinh answer.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

VLM image encoder và language backbone tạo contextual page vectors, project về chiều thấp và normalize. Text query tokens được đưa vào cùng embedding space; mỗi query token lấy MaxSim qua page vectors rồi cộng. Page embeddings có thể index offline, candidate retrieval/reranking tùy serving design. Patch vectors không phải object boxes của từng chart.

```math
S(q,page)=\sum_i\max_j\langle q_i,v_j^{page}\rangle
```

Multi-vector index tốn storage; small fonts phụ thuộc resolution và processor. Page-level recall chưa xác định exact evidence/citation region, cần grounding ở downstream. So cùng corpus/queries, báo latency/index size và subsets charts/tables/text; không bỏ baseline OCR chỉ vì pipeline mới OCR-free.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Visually rich document retrieval không phụ thuộc OCR text-only](../../docs/assets/papers-v2/nlpv2-099.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2407.01449#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình OCR/chunk retrieval so image-page late interaction. Giữ nhiều visual content không tự có nghĩa answer hay fact verification đã được giải quyết.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab MaxSim giữa text-query vectors và page-patch vectors tổng hợp; không tải pretrained VLM.

Chạy: `python examples/nlpv2/099-colpali.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
q=F.normalize(torch.randn(4,16),dim=-1);page=F.normalize(torch.randn(3,20,16),dim=-1);sim=torch.einsum('qd,pnd->pqn',q,page);score=sim.max(-1).values.sum(-1)
assert score.shape==(3,)
print('visualpage lateinteractionranking:',score.argsort(descending=True).tolist())
```

## Câu hỏi và ablation cần tự trả lời

Text-only/OCR/visual cùng queries; tách charts, tables và small fonts. Report index size, latency, processor resolution và giới hạn page-vs-region retrieval.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2407.01449)
- [PDF gốc](https://arxiv.org/pdf/2407.01449)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
