# Late-interaction retrieval và token-level MaxSim

> NLPV2 · 021/100 · Retrieval and knowledge access

## Vấn đề nghiên cứu

Bi-encoder nén cả passage thành một vector, mất token-level matching; cross-encoder đọc từng query–document pair nên quá đắt khi corpus lớn. Cần interaction chi tiết mà vẫn index document offline.

## Vì sao phương pháp tiếp theo xuất hiện?

Dense single-vector retrieval → ColBERT late interaction. Query và document được encode riêng thành nhiều token vectors; scoring dùng MaxSim giữa mỗi query token với document tokens rồi cộng. Chi phí nằm ở multi-vector index và candidate scoring thay vì cross-attention toàn cặp.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Encoder xuất contextual token vectors, project chiều thấp và L2-normalize. Với mỗi query token q_i, lấy max cosine qua d_j; cộng qua query tokens. Documents encode offline, punctuation masking/query augmentation theo implementation. Token-level retrieval/ANN lấy candidate set, rồi exact MaxSim rerank; full-corpus brute force toy không đại diện serving.

```math
S(q,d)=\sum_{i=1}^{|q|}\max_{j\le|d|}q_i^Td_j
```

MaxSim không one-to-one: nhiều query tokens có thể dùng cùng document token. Index storage tăng theo số document tokens; compression là bước nâng cấp riêng. Report MRR/nDCG/Recall, latency và index size. Query expansion dài có thể đổi score scale; padding tokens cần mask trước max.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Late-interaction retrieval và token-level MaxSim](../../docs/assets/papers-v2/nlpv2-021.webp)

*Hình gốc · Figure 3 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2004.12832#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo query tokens qua MaxSim với document tokens rồi sum. Các document vectors nằm ngoài online query encoding; đó là lý do late interaction khác cross-encoder.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab MaxSim với hai passages và token padding mask, gradient đi qua các maxima được chọn.

Chạy: `python examples/nlpv2/021-colbert.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
q=F.normalize(torch.randn(3,16),dim=-1);d=F.normalize(torch.randn(2,7,16),dim=-1)
s=torch.einsum('qc,dlc->dql',q,d);valid=torch.tensor([[1]*7,[1]*4+[0]*3]).bool()
s=s.masked_fill(~valid[:,None,:],-torch.inf);score=s.max(-1).values.sum(-1)
assert score.shape==(2,)
print('late interaction scores:',score.tolist())
```

## Câu hỏi và ablation cần tự trả lời

So mean-pool dot product với MaxSim cùng backbone; measure index bloat. Tạo query nhiều synonyms để xem double-counting và redundancy ảnh hưởng ranking.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2004.12832)
- [PDF gốc](https://arxiv.org/pdf/2004.12832)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-retrieval](../../projects/nlp-retrieval/README.md) và chạy [notebook từng bước](../../projects/nlp-retrieval/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
