# Distant supervision: bag-level selective attention và label noise

> NLPV2 · 015/100 · Structured information extraction

## Vấn đề nghiên cứu

Distant supervision gán relation từ knowledge base cho mọi câu chứa entity pair, nhưng nhiều câu chỉ nhắc hai entity mà không phát biểu quan hệ. Sentence label vì vậy rất nhiễu.

## Vì sao phương pháp tiếp theo xuất hiện?

Hard at-least-one multi-instance learning chọn một câu có score cao. Selective attention over instances học trọng số các câu trong bag theo relation, giúp nhiều evidence tốt cùng góp mà câu nhiễu được giảm trọng số.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Mỗi bag gồm sentences của một entity pair. CNN/encoder xuất vector x_i; attention relation-specific tính compatibility với relation embedding, softmax trong bag rồi weighted sum thành bag vector. Classifier học từ bag labels. Padding sentence phải mask; bag size bias là một confound khi so attention scores.

```math
\alpha_i^{(r)}=\operatorname{softmax}_i(x_i^TAr),\quad s^{(r)}=\sum_i\alpha_i^{(r)}x_i
```

Attention weight cao không tự chứng minh câu là rationale đúng; objective chỉ supervise bag. KB missing facts làm negative labels nhiễu; splits theo entity pair quan trọng để tránh memorization. PR curve/AUC bag-level khác sentence-level F1. Nếu mọi câu trong bag đều không thể hiện relation, at-least-one assumption vẫn sai.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Distant supervision: bag-level selective attention và label noise](../../docs/assets/papers-v2/nlpv2-015.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://aclanthology.org/P16-1200.pdf#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo nhiều câu qua sentence encoder, các alpha weights và bag representation. Relation query thay đổi trọng số của cùng một tập câu.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab relation-specific bag pooling và đổi thứ tự câu để kiểm tra permutation invariance.

Chạy: `python examples/nlpv2/015-distant-re.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(6,20);r=torch.randn(3,20)
a=(x@r.T).softmax(0);bag=a.T@x
perm=torch.randperm(6);again=(x[perm]@r.T).softmax(0).T@x[perm]
assert torch.allclose(bag,again,atol=1e-6)
print('relation-specific bag vectors:',tuple(bag.shape))
```

## Câu hỏi và ablation cần tự trả lời

So average/max/selective pooling, stratify theo bag size; inject irrelevant sentences để xem robustness. Đánh giá rationale bằng annotation riêng nếu muốn claim explainability.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://aclanthology.org/P16-1200.pdf)
- [PDF gốc](https://aclanthology.org/P16-1200.pdf)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-relation](../../projects/nlp-relation/README.md) và chạy [notebook từng bước](../../projects/nlp-relation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
