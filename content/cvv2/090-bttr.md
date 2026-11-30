# Handwritten mathematical expressions: bidirectional sequence decoding

> CVV2 · 090/100 · OCR and document structure

## Vấn đề nghiên cứu

Handwritten math recognition không chỉ đọc chuỗi characters: superscript, subscript, fractions và nesting tạo2D syntax. Một token sai brace hoặc order có thể làm biểu thức invalid dù CER nhỏ.

## Vì sao phương pháp tiếp theo xuất hiện?

CNN+attention L2R LaTeX decoding→BTTR chia sẻ transformer decoder cho L2R và R2L training, khai thác context hai hướng và giảm lệch do một phía khó nhìn. Output vẫn serialized LaTeX, không phải direct2D expression graph.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

CNN encoder cho visual features có2D positional information. Decoder causal với direction-specific start token/embedding, train hai reversed target sequences. R2L đảo token order theo serialization rule, không mirror image. Inference có thể dùng bidirectional hypotheses scoring/beam theo implementation; không concat hai strings tùy ý. Vocabulary gồm operators, braces, layout commands; EOS và parsing validity cần xử lý.

```math
L=L_{L2R}+L_{R2L}=-\sum_t\log p(y_t|y_{<t},I)-\sum_t\log p(y_{L-t+1}|y_{>L-t+1},I)
```

Expression recognition rate exact quan trọng hơn chỉ token accuracy; normalized LaTeX có nhiều strings cùng nghĩa nên evaluator cần canonicalization đúng. Extra language prior có thể sửa syntax nhưng sai math. CROHME writer-disjoint splits và augment phải giữ symbols/layout. Pretraining/extra printed math data phải khai báo khi so paper.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Handwritten mathematical expressions: bidirectional sequence decoding](../../docs/assets/papers-v2/cvv2-090.webp)

*Hình gốc · Fig. 1 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2105.02412#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình image encoder và bidirectional training decoder: hướng decode khác nhau nhưng image features chung. Theo direction tokens, targets và loss; không đọc attention map như parse tree.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab reverse token sequence bảo toàn tokens và balance-brace parser cho L2R output. Kiểm tra syntax không chứng minh semantic equivalence.

Chạy: `python examples/cvv2/090-bttr.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
y=['\frac','{','a','+','b','}','{','c','}'];rev=list(reversed(y));assert list(reversed(rev))==y
balance=0
for tok in y:
 balance += (tok=='{')-(tok=='}')
 assert balance>=0
assert balance==0
print('R2L training tokens:',rev)
```

## Câu hỏi và ablation cần tự trả lời

L2R-only/R2L-only/joint same decoder budget; report exact expression rate, syntax validity và symbol/layout errors. Tạo fractions nesting, subscripts và visually similar symbols để phân tích error propagation.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2105.02412)
- [PDF gốc](https://arxiv.org/pdf/2105.02412)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ocr](../../projects/cv-ocr/README.md) và chạy [notebook từng bước](../../projects/cv-ocr/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
