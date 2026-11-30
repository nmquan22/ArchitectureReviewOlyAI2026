# Domain-adversarial representation và gradient reversal

> CVV2 · 015/100 · Learning under distribution shift

## Vấn đề nghiên cứu

Domain-adversarial learning muốn feature giữ task signal nhưng khó phân biệt nguồn train/target. Assumption mấu chốt: align marginal feature distributions phải hỗ trợ cùng decision function.

## Vì sao phương pháp tiếp theo xuất hiện?

Source-only predictor suy giảm ở target → domain classifier đo feature shift → gradient reversal làm encoder đánh lừa domain classifier → thêm class-conditional alignment khi marginal matching làm trộn classes.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Encoder nối task head và domain head. Domain head minimize domain CE; encoder nhận dấu âm cho domain gradient trong khi vẫn minimize task loss. GRL forward là identity, backward nhân−lambda. Cần phân biệt optimizer min–max với nhân loss âm rồi vô tình train domain head sai dấu.

```math
\min_{encoder,task}L_{task}-\lambda L_{domain},\qquad \min_{domain\ head}L_{domain}
```

Không có target labels không bảo đảm adaptation hữu ích: label shift hoặc target classes không có ở source có thể gây negative transfer. Domain accuracy gần chance có thể do encoder collapse, nên vẫn phải đo task retention.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Domain-adversarial representation và gradient reversal](../../docs/assets/papers-v2/cvv2-015.webp)

*Hình gốc · Figure 1 · trang PDF 12. [Mở PDF nguồn](https://arxiv.org/pdf/1505.07818#page=12). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Tìm điểm tách task/domain branches và GRL chỉ nằm trên đường domain→encoder. Task labels của target không được ngầm đưa vào supervised task loss.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Dùng autograd.Function để kiểm tra chính xác backward sign của GRL; đây là cơ chế không có trong một classifier thông thường.

Chạy: `python examples/cvv2/015-dann.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,scale):ctx.scale=scale;return x.view_as(x)
    @staticmethod
    def backward(ctx,g):return -ctx.scale*g,None
x=torch.tensor([1.,2.],requires_grad=True)
y=Reverse.apply(x,.7); y.sum().backward()
assert torch.allclose(x.grad,torch.tensor([-.7,-.7]))
print('reversed gradient',x.grad.tolist())
```

## Câu hỏi và ablation cần tự trả lời

Tạo label-shift example mà marginal domain alignment làm classes lẫn nhau. Vì sao domain confusion đơn lẻ chưa chứng minh feature tốt?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1505.07818)
- [PDF gốc](https://arxiv.org/pdf/1505.07818)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-domain](../../projects/cv-domain/README.md) và chạy [notebook từng bước](../../projects/cv-domain/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
