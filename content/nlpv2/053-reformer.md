# LSH attention và reversible sequence layers

> NLPV2 · 053/100 · Sequence architectures and memory

## Vấn đề nghiên cứu

Self-attention quadratic và lưu activations nhiều layers làm long sequences tốn memory. Tăng context không chỉ là sửa attention: feedforward và backward activation storage cũng lớn.

## Vì sao phương pháp tiếp theo xuất hiện?

Full attention→Reformer LSH attention; residual blocks→reversible layers, FFN chunking. LSH gom vectors tương tự vào buckets để chỉ attend local sorted chunks, nhiều hash rounds giảm missed neighbors.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Shared QK projection phù hợp similarity hashing; random rotations và argmax signed projections cho bucket IDs. Sort tokens theo buckets, chunk attention với neighboring chunks, undo sorting; causal/duplicate/self masks giữ semantics. Reversible split state có thể tái tạo input từ outputs trong backward, giảm activation memory nhưng numerical/implementation constraints còn.

```math
y_1=x_1+F(x_2),\quad y_2=x_2+G(y_1);\quad x_2=y_2-G(y_1),\ x_1=y_1-F(x_2)
```

LSH approximate neighbors, not exact full attention; sorting/hash overhead có thể chậm ở short sequences. Reversible dropout cần reproduce RNG để backward reconstruction đúng. Report quality-memory-time theo length, không chỉ asymptotic O(LlogL). Lab reversible algebra only.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: LSH attention và reversible sequence layers](../../docs/assets/papers-v2/nlpv2-053.webp)

*Hình gốc · Figure 1 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2001.04451#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình random rotations/hash buckets giải thích candidate attention. Reversibility nằm ở residual layer design, là contribution khác LSH.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab invertible additive coupling và reconstruction numerical error, không custom autograd memory optimization.

Chạy: `python examples/nlpv2/053-reformer.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
f=nn.Linear(8,8);g=nn.Linear(8,8);x1=torch.randn(3,8);x2=torch.randn(3,8)
y1=x1+f(x2);y2=x2+g(y1);r2=y2-g(y1);r1=y1-f(r2)
assert torch.allclose(r1,x1,atol=1e-6) and torch.allclose(r2,x2,atol=1e-6)
print('reversible reconstruction error:',(r1-x1).abs().max().item())
```

## Câu hỏi và ablation cần tự trả lời

LSH rounds/bucket size sweep, measure recall of full-attention top neighbors. Separate gains reversible vs sparse attention; benchmark real walltime at short/long contexts.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2001.04451)
- [PDF gốc](https://arxiv.org/pdf/2001.04451)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
