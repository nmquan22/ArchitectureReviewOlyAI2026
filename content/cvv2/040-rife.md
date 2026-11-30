# Video interpolation: intermediate flow và occlusion-aware synthesis

> CVV2 · 040/100 · Motion and temporal reasoning

## Vấn đề nghiên cứu

Frame interpolation cần ảnh ở thời điểm chưa quan sát. Ước lượng flow giữa hai đầu rồi chia đôi không đúng khi occlusion, acceleration hoặc vật biến dạng.

## Vì sao phương pháp tiếp theo xuất hiện?

Conventional pipelines flow → depth/context → synthesis khá phức tạp. RIFE học trực tiếp intermediate flows để warp cả hai endpoint tới thời gian t; privileged teacher dùng frame GT trong training rồi distill cho student không thấy GT ở inference.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

IFNet nhiều scale dự đoán flow t→0, t→1 và fusion mask. Warp hai endpoint theo intermediate flows rồi trộn với mask, refinement giảm artifacts. Teacher branch được quyền nhìn I_t khi train; distillation đưa guidance sang student. Teacher không được dùng trong test: đó là leakage nếu tự làm benchmark.

```math
\hat I_t=M_t\odot W(I_0,F_{t\to0})+(1-M_t)\odot W(I_1,F_{t\to1})
```

PSNR/SSIM cần nhất quán crop và t; perceptual sharpness có thể đổi dù PSNR tăng. Disoccluded content không xuất hiện ở hai ảnh phải dựa prior, không giải được chỉ bằng warp. Fast motion, scene cut và rolling shutter là failure modes quan trọng. Lab chỉ cô lập fusion mask gradients.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Video interpolation: intermediate flow và occlusion-aware synthesis](../../docs/assets/papers-v2/cvv2-040.webp)

*Hình gốc · Fig. 2 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2011.06294#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo student/teacher và đường privileged distillation; frame giữa ground truth chỉ đi vào teacher khi train. Tách flow estimation khỏi final frame fusion.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab hai warped endpoint giả lập và learnable sigmoid mask; gradient đi vào mask theo chênh lệch ảnh nguồn.

Chạy: `python examples/cvv2/040-rife.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
a=torch.rand(1,3,4,4);b=torch.rand_like(a);logit=torch.zeros(1,1,4,4,requires_grad=True)
m=logit.sigmoid();out=m*a+(1-m)*b
(out-a).square().mean().backward()
assert logit.grad.abs().sum()>0
print('fusion gradient norm:',logit.grad.norm().item())
```

## Câu hỏi và ablation cần tự trả lời

So training có/không teacher cùng student compute; evaluate t khác0.5 và occlusion. Kiểm tra scene-cut detector có nên bypass interpolation thay vì tạo ảnh lai.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2011.06294)
- [PDF gốc](https://arxiv.org/pdf/2011.06294)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-flow](../../projects/cv-flow/README.md) và chạy [notebook từng bước](../../projects/cv-flow/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
