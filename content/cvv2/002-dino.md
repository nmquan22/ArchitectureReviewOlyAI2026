# Self-distillation không nhãn: centering, sharpening và teacher dynamics

> CVV2 · 002/100 · Representation learning

## Vấn đề nghiên cứu

Một teacher là EMA của student có thể tạo supervision semantic mà không có nhãn thế nào? DINO dùng phân bố trên prototypes, khác hồi quy vector BYOL và khác contrastive negatives.

## Vì sao phương pháp tiếp theo xuất hiện?

Instance contrastive yêu cầu negative design → tự distill giữa views → dùng teacher chậm hơn để tạo target → chống target quá đều hoặc quá tập trung bằng sharpening và centering. Không có nhãn không có nghĩa không có cơ chế chống collapse.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Student và teacher dùng các crop khác nhau; head trả K logits. Teacher subtract running center rồi softmax temperature thấp; student dùng temperature khác. Cross-entropy khớp distribution giữa views, stop-gradient ở teacher. Center theo batch thống kê output; EMA cập nhật weights là một state khác, không được nhầm hai moving averages.

```math
p_t=\operatorname{softmax}((z_t-c)/\tau_t),\quad L=-\sum_kp_t(k)\log\operatorname{softmax}(z_s/\tau_s)_k
```

Centering chống một vài dimensions thống trị; sharpening tránh target đồng đều. Hai cơ chế phải cân bằng, nên hạ temperature tùy ý có thể làm training mất ổn định. Attention maps có thể gợi object structure nhưng không phải segmentation labels hay bằng chứng grounding nhân quả.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Self-distillation không nhãn: centering, sharpening và teacher dynamics](../../docs/assets/papers-v2/cvv2-002.webp)

*Hình gốc · Figure 2 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2104.14294#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Nhìn đường teacher: output được center/sharpen và detach. So với nhánh student để nhận ra EMA không nằm trong computational graph của optimizer.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Thực hiện teacher distribution có stop-gradient và center update; kiểm tra gradient chỉ đi qua student. Đây là lõi distillation, chưa tái tạo multi-crop training và schedule của paper.

Chạy: `python examples/cvv2/002-dino.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
student=nn.Linear(16,7); teacher=nn.Linear(16,7)
teacher.load_state_dict(student.state_dict()); teacher.requires_grad_(False)
center=torch.zeros(1,7); x=torch.randn(8,16)
s=student(x+.1*torch.randn_like(x))
with torch.no_grad():
    t=teacher(x); target=((t-center)/.07).softmax(-1)
loss=-(target*F.log_softmax(s/.1,-1)).sum(-1).mean(); loss.backward()
with torch.no_grad(): center.mul_(.9).add_(t.mean(0,keepdim=True),alpha=.1)
assert student.weight.grad is not None and teacher.weight.grad is None
print('entropy',-(target*target.clamp_min(1e-9).log()).sum(-1).mean().item())
```

## Câu hỏi và ablation cần tự trả lời

Tắt centering hoặc thay đổi teacher temperature riêng. Đo occupancy prototypes và feature variance cùng downstream metric, không chỉ loss distillation.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2104.14294)
- [PDF gốc](https://arxiv.org/pdf/2104.14294)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ssl](../../projects/cv-ssl/README.md) và chạy [notebook từng bước](../../projects/cv-ssl/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
