# Unsupervised contrastive retrieval và negative design

> NLPV2 · 030/100 · Retrieval and knowledge access

## Vấn đề nghiên cứu

Dense retriever thường cần labeled query–positive pairs. Unlabeled corpora lớn nhưng không có câu hỏi; cần objective tạo semantic retrieval behavior mà không dựa relevance labels.

## Vì sao phương pháp tiếp theo xuất hiện?

Inverse cloze objectives và generic sentence contrastive → Contriever: random crops cùng document là positive views, momentum contrast với queue nhiều negatives, encoder representations transfer qua retrieval domains.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Hai spans/crops của cùng document được encode; mean pooling contextual tokens tạo embedding. Contrastive loss kéo positive và đẩy queue negatives, momentum encoder ổn định keys. Crops cùng doc chỉ weak positive: document multi-topic có thể chứa spans không liên quan. Unsupervised pretraining và supervised fine-tuning là hai settings phải tách.

```math
L=-\log\frac{\exp(q^Tk^+/\tau)}{\exp(q^Tk^+/\tau)+\sum_{k^-\in Q}\exp(q^Tk^-/\tau)},\quad \theta_k\leftarrow m\theta_k+(1-m)\theta_q
```

Pooling cần attention mask, không average padding. Queue keys stale nhưng đa dạng; duplicate documents tạo false negatives. Zero-shot BEIR results phụ thuộc corpus/pretraining và normalization recipe, không đồng nhất mọi dual-encoder. Lab InfoNCE + momentum update, không full pretraining.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Unsupervised contrastive retrieval và negative design](../../docs/assets/papers-v2/nlpv2-030.webp)

*Hình gốc · Figure 1 · trang PDF 5. [Mở PDF nguồn](https://arxiv.org/pdf/2112.09118#page=5). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Paper hình retrieval comparison là kết quả, không architecture drawing. Đọc training method và positive crop/negative queue equations để hiểu mechanism đằng sau bars.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab contrastive objective với detached key queue và EMA parameters.

Chạy: `python examples/nlpv2/030-contriever.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
online=nn.Linear(16,16,bias=False);target=nn.Linear(16,16,bias=False);target.load_state_dict(online.state_dict())
x=torch.randn(4,16);q=F.normalize(online(x),dim=-1)
with torch.no_grad():k=F.normalize(target(x+.02*torch.randn_like(x)),dim=-1)
queue=F.normalize(torch.randn(20,16),dim=-1);logits=torch.cat([(q*k).sum(-1,keepdim=True),q@queue.T],1)/.1
loss=F.cross_entropy(logits,torch.zeros(4,dtype=torch.long));loss.backward()
with torch.no_grad():
 for a,b in zip(target.parameters(),online.parameters()):a.mul_(.99).add_(b,alpha=.01)
assert target.weight.grad is None
print('contrastive loss:',loss.item())
```

## Câu hỏi và ablation cần tự trả lời

So crop lengths và overlap; remove duplicate docs khỏi queue; tách unsupervised zero-shot và supervised adaptation. Report domain-by-domain metrics, tránh average che domain failures.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2112.09118)
- [PDF gốc](https://arxiv.org/pdf/2112.09118)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-retrieval](../../projects/nlp-retrieval/README.md) và chạy [notebook từng bước](../../projects/nlp-retrieval/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
