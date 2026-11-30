# Entity linking: bi-encoder retrieval và cross-encoder disambiguation

> NLPV2 · 016/100 · Structured information extraction

## Vấn đề nghiên cứu

Entity linking cần phân biệt cùng surface form theo context và truy xuất từ hàng triệu Wikipedia entities. Cross-encoder mọi candidate với mọi mention là quá chậm.

## Vì sao phương pháp tiếp theo xuất hiện?

Alias lookup có recall kém với mentions lạ. BLINK dùng bi-encoder để retrieve candidates trong dense space, sau đó cross-encoder rerank top-k để đọc tương tác token chi tiết. Đây là candidate generation + disambiguation hai chi phí khác nhau.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Mention encoder đọc context với special mention markers; entity encoder đọc title+description. Dot product cho ANN retrieval. Cross-encoder concat mention context với từng candidate description và xuất score. Training bi-encoder dùng negatives in-batch/hard; reranker dùng candidate lists. Index entity embeddings phải tương thích encoder checkpoint.

```math
s_{bi}(m,e)=f(m)^Tg(e),\quad p(e|m,C)=\operatorname{softmax}_{e\in C}s_{cross}(m,e)
```

Recall@k là trần của end-to-end accuracy; reranker không thể cứu gold entity ngoài candidate set. NIL entities cần thiết kế riêng, original closed-world setup không tự giải open world. Entity popularity và shared aliases gây leakage nếu split không đúng. Report latency/index storage cùng accuracy.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Entity linking: bi-encoder retrieval và cross-encoder disambiguation](../../docs/assets/papers-v2/nlpv2-016.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/1911.03814#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc bi-encoder retrieve bên trái rồi cross-encoder rerank bên phải; entity descriptions được encode offline ở giai đoạn retrieval.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab bi-encoder retrieval top-k và gold recall, chưa train encoders. F.normalize ở đây dùng cosine toy, không mặc định BLINK luôn normalize.

Chạy: `python examples/nlpv2/016-blink.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
entities=F.normalize(torch.randn(100,24),dim=-1);gold=torch.tensor([7,31,88]);mentions=entities[gold]+.01*torch.randn(3,24)
scores=mentions@entities.T;ids=scores.topk(5,dim=-1).indices
recall=(ids==gold[:,None]).any(1).float().mean()
assert recall==1
print('candidate recall@5:',recall.item())
```

## Câu hỏi và ablation cần tự trả lời

So k=10/50/100, vẽ recall và reranker accuracy conditional on gold in candidates. Thay description bằng title-only để xem kiến thức text đóng góp bao nhiêu.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1911.03814)
- [PDF gốc](https://arxiv.org/pdf/1911.03814)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-relation](../../projects/nlp-relation/README.md) và chạy [notebook từng bước](../../projects/nlp-relation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
