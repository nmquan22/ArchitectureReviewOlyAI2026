# Intermediate-layer distillation và task-specific compression

> NLPV2 · 077/100 · Learning, adaptation and optimization

## Vấn đề nghiên cứu

Small student classifier chỉ distill final logits có thể khó học teacher representations từ ít task data. Intermediate transformer knowledge mang attention/hidden structure hữu ích.

## Vì sao phương pháp tiếp theo xuất hiện?

Logit distillation→TinyBERT transformer-level distillation ở embedding, hidden states, attention và prediction layers; general distillation rồi task-specific distillation. Layer alignment mapping teacher depth→student depth là design choice cần khai báo.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Project student hidden dimension lên teacher dimension trước MSE; attention matrices per matched layers/heads dùng loss theo paper, không arbitrary attention explanations. Teacher frozen/eval, student receives gradients. Data augmentation/task stages bổ sung supervision; padding positions phải mask đúng normalization. Teacher compute cost thuộc training resources.

```math
L=\lambda_eL_{emb}+\lambda_h\sum_l\|W H_l^S-H_{g(l)}^T\|^2+\lambda_aL_{att}+\lambda_pL_{pred}
```

Teacher errors/bias truyền student; smaller latency cần actual inference benchmark, parameter count alone không đủ. Attention head count mismatch cần alignment, không reshape bừa. Lab hidden projection and teacher detach, not full TinyBERT training.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Intermediate-layer distillation và task-specific compression](../../docs/assets/papers-v2/nlpv2-077.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/1909.10351#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình general/task-specific distillation stages. Tách contribution intermediate losses và augmented task data, không gán tất cả gain cho head matching.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab hidden-state loss weighted by valid token mask, teacher no gradient.

Chạy: `python examples/nlpv2/077-tinybert.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
s=torch.randn(2,7,16,requires_grad=True);t=torch.randn(2,7,32);proj=nn.Linear(16,32);mask=torch.tensor([[1]*7,[1]*4+[0]*3]).bool()
error=(proj(s)-t.detach()).square().mean(-1);loss=(error*mask).sum()/mask.sum();loss.backward()
assert s.grad[1,4:].abs().sum()==0
print('masked intermediate distillation loss:',loss.item())
```

## Câu hỏi và ablation cần tự trả lời

Logits-only vs hidden/attention losses same data; teacher/student depth alignment sweep. Report latency, memory and per-task quality, teacher compute included.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1909.10351)
- [PDF gốc](https://arxiv.org/pdf/1909.10351)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
