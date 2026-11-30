# Table question answering với cell selection và aggregation

> NLPV2 · 044/100 · Programs, tables and numerical reasoning

## Vấn đề nghiên cứu

Table QA cần chọn cells và aggregate, nhưng table structure không nằm trong plain text token order. Labels chỉ answer có thể không chỉ rõ cells/operation tạo answer.

## Vì sao phương pháp tiếp theo xuất hiện?

Serialize table+seq2seq→TAPAS table-aware BERT với row/column/type embeddings, cell selection và aggregation heads. Weak supervision dùng answer để học selection/operations thay vì cần full SQL program cho mọi sample.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Question+flattened table tokens đi vào transformer có table-specific token-type channels. Token scores gộp về cell probabilities; aggregation head chọn NONE/SUM/COUNT/AVERAGE theo task configuration. Numeric values hỗ trợ differentiable expected answer loss trong weak supervision. Cells nhiều subwords không được count mỗi subword như một row riêng.

```math
\hat a_{sum}=\sum_c p_c v_c,\quad \hat a_{count}=\sum_c p_c,\quad \hat a_{avg}=\frac{\sum_cp_cv_c}{\sum_cp_c}
```

Numeric answer có nhiều spurious selections cùng sum, vì vậy weak answer loss không chứng minh correct reasoning. Large tables cần truncation/retrieval, aggregation set giới hạn expressiveness. Denotation accuracy cần official normalization, thêm cell/operation labels evaluation nếu có. Lab expected aggregation only.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Table question answering với cell selection và aggregation](../../docs/assets/papers-v2/nlpv2-044.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2004.02349#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình cell-selection branch và aggregation head cùng đọc table encoder. Numeric values không phải output tokens từng chữ trong một decoder AR.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab soft cell selection và SUM/COUNT/AVERAGE, guard zero denominator.

Chạy: `python examples/nlpv2/044-tapas.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
value=torch.tensor([2.,5.,8.]);logit=torch.tensor([2.,-1.,1.],requires_grad=True);p=logit.sigmoid()
s=(p*value).sum();count=p.sum();avg=s/count.clamp_min(1e-6)
(s-10).square().backward();assert logit.grad is not None
print('soft SUM/COUNT/AVG:',s.item(),count.item(),avg.item())
```

## Câu hỏi và ablation cần tự trả lời

Gold cell supervision vs answer-only; test equal-sum distractors để lộ spurious programs. Evaluate unseen schemas, long tables và number formats/currencies.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2004.02349)
- [PDF gốc](https://arxiv.org/pdf/2004.02349)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-candidates](../../projects/nlp-candidates/README.md) và chạy [notebook từng bước](../../projects/nlp-candidates/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
