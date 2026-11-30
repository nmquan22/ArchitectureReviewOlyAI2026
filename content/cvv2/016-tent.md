# Test-time adaptation: entropy minimization và failure modes

> CVV2 · 016/100 · Learning under distribution shift

## Vấn đề nghiên cứu

Test-time adaptation cập nhật model từ input chưa nhãn trong lúc inference. TENT tối ưu entropy bằng một số normalization parameters; nó khác train-time domain adaptation và cần protocol state rõ.

## Vì sao phương pháp tiếp theo xuất hiện?

Freeze model toàn bộ → điều chỉnh normalization statistics theo target batch → thêm entropy minimization để sharpen outputs → kiểm tra drift/collapse khi stream không stationary.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Chỉ affine scale/bias của normalization layers được chọn để tối ưu; weights còn lại giữ cố định theo setting gốc. Dùng batch statistics giúp thích nghi nhưng batch size/composition trở thành một phần thuật toán. Episodic reset và continual adaptation cho kết quả khác nhau, phải chỉ rõ checkpoint được reset khi nào.

```math
L_{TENT}=-\mathbb E_x\sum_c p_\theta(c|x)\log p_\theta(c|x)
```

Model confidently wrong có entropy thấp, nên objective không bảo đảm correctness. Class imbalance, outliers và adversarial inputs có thể làm drift; inference order ảnh hưởng score nếu parameters được giữ giữa batches.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Test-time adaptation: entropy minimization và failure modes](../../docs/assets/papers-v2/cvv2-016.webp)

*Hình gốc · Figure 3 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2006.10726#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Nhìn phần parameters được thích nghi, không chỉ loss entropy. Cùng một sơ đồ inference có thể có train-mode normalization dù task head đang không nhận supervision.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Cô lập entropy loss và gradient normalization affine parameters, không update toàn encoder vô tình.

Chạy: `python examples/cvv2/016-tent.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
norm=nn.BatchNorm1d(8,affine=True,track_running_stats=False)
head=nn.Linear(8,3).requires_grad_(False)
x=torch.randn(12,8)
p=head(norm(x)).softmax(-1)
loss=-(p*p.clamp_min(1e-9).log()).sum(-1).mean(); loss.backward()
assert norm.weight.grad is not None and head.weight.grad is None
print('entropy',loss.item())
```

## Câu hỏi và ablation cần tự trả lời

So reset per batch với continual update và đảo thứ tự stream. Nếu prediction dồn một class, entropy có thể cải thiện trong khi accuracy giảm không?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2006.10726)
- [PDF gốc](https://arxiv.org/pdf/2006.10726)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-domain](../../projects/cv-domain/README.md) và chạy [notebook từng bước](../../projects/cv-domain/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
