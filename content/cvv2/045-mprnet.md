# Multi-stage restoration và supervised feature refinement

> CVV2 · 045/100 · Restoration and inverse imaging

## Vấn đề nghiên cứu

Một forward ở resolution thấp dễ mất chi tiết; chạy toàn bộ network ở full resolution tốn memory. Restoration cũng cần truyền thông tin giữa global context và fine details.

## Vì sao phương pháp tiếp theo xuất hiện?

Single-stage U-Net → multi-stage progressive restoration. MPRNet kết hợp encoder-decoder stages với stage cuối giữ full resolution, supervised attention modules và cross-stage feature fusion để stage sau đọc cả features lẫn intermediate reconstruction.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Các stages đầu học multi-scale context; SAM tạo ảnh intermediate, dùng ground truth supervision và attention để gate features truyền tiếp. CSFF đưa encoder/decoder features của stage trước sang stage sau. ORSNet stage cuối giữ original resolution, giảm mất chi tiết do downsampling.

```math
L=\sum_s[L_{char}(\hat I_s,I)+\lambda L_{edge}(\hat I_s,I)],\quad L_{char}=\sqrt{(\hat I-I)^2+\epsilon^2}
```

Multi-stage không có nghĩa lấy output ảnh lặp lại qua cùng weights; MPRNet có thông tin feature cấp sâu và modules riêng. Crop strategy và memory tăng theo stages cần báo. Intermediate supervision có thể ép stages giống nhau nếu weights loss không phù hợp. Lab kiểm tra Charbonnier khác L1 near zero.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Multi-stage restoration và supervised feature refinement](../../docs/assets/papers-v2/cvv2-045.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2102.02808#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo stages, các SAM và đường CSFF; stage cuối original-resolution không có cùng layout với các U-Net stages đầu.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab Charbonnier và gradient có đạo hàm trơn quanh0, thích hợp hiểu restoration loss.

Chạy: `python examples/cvv2/045-mprnet.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
r=torch.tensor([0.,1e-4,.1],requires_grad=True);eps=1e-3
loss=torch.sqrt(r*r+eps*eps).sum();loss.backward()
assert r.grad[0]==0 and 0<r.grad[1]<1
print('Charbonnier gradients:',r.grad.tolist())
```

## Câu hỏi và ablation cần tự trả lời

Giữ parameters, so deeper single-stage với multi-stage; bỏ CSFF và SAM riêng. Phân tích edge loss có cải thiện thin structures hay tăng ringing.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2102.02808)
- [PDF gốc](https://arxiv.org/pdf/2102.02808)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-restoration](../../projects/cv-restoration/README.md) và chạy [notebook từng bước](../../projects/cv-restoration/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
