# Stereo depth: disparity cost volume và 3D aggregation

> CVV2 · 025/100 · Correspondence and depth

## Vấn đề nghiên cứu

Stereo rectified làm matching thành tìm disparity theo một chiều, nhưng pixel lặp, bề mặt phản chiếu và vùng không texture khiến matching cost độc lập rất nhiễu.

## Vì sao phương pháp tiếp theo xuất hiện?

Block matching → learned Siamese cost → GC-Net 3D regularization. PSMNet bổ sung spatial pyramid pooling để có ngữ cảnh lớn trước khi xây cost volume và stacked 3D hourglass để regularize không gian-disparity.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Feature trái/phải được concat ở mọi disparity d thành B×2C×D×H×W. SPP đưa ngữ cảnh đa tỉ lệ vào feature. 3D CNN học mặt cost nhất quán; softmax trên negative cost thành xác suất disparity và soft argmin lấy expectation subpixel. Disparity khác depth: Z=fB/d, không ổn định khi d gần0.

```math
\hat d(x)=\sum_{d=0}^{D-1}d\,\operatorname{softmax}(-c(x,d)),\qquad Z(x)=fB/\hat d(x)
```

Smooth L1 có intermediate supervision ở stacked hourglasses. Cost volume tăng tuyến tính theo max disparity và 3D CNN rất tốn memory. Expectation của phân bố hai mode có thể nằm ở disparity không mode nào tin; cần xem entropy, confidence và lỗi vùng occlusion. Calibration intrinsics/baseline sai không được chữa bằng giảm EPE disparity.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Stereo depth: disparity cost volume và 3D aggregation](../../docs/assets/papers-v2/cvv2-025.webp)

*Hình gốc · Figure 1 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/1803.08669#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo SPP, cost volume, các hourglass và đầu disparity regression. Trục disparity là chiều thứ ba của 3D regularizer, khác feature channel.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab tạo cost có minimum giữa hai disparity; soft argmin có gradient và biểu diễn subpixel. Kiểm tra ảnh hưởng temperature.

Chạy: `python examples/cvv2/025-psmnet.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
d=torch.arange(12.)
cost=(d-4.3).square().requires_grad_()
p=(-cost/0.5).softmax(0); pred=(p*d).sum()
loss=(pred-4.4).square();loss.backward()
assert cost.grad.abs().sum()>0
print('disparity / entropy:',pred.item(),-(p*p.clamp_min(1e-8).log()).sum().item())
```

## Câu hỏi và ablation cần tự trả lời

So concat cost và groupwise correlation cùng memory; đánh giá D1/EPE theo texture/occlusion. Vì sao cùng sai số disparity 1 pixel lại gây depth error rất khác ở vật gần và xa?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1803.08669)
- [PDF gốc](https://arxiv.org/pdf/1803.08669)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-stereo](../../projects/cv-stereo/README.md) và chạy [notebook từng bước](../../projects/cv-stereo/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
