# Optical flow: pyramid, warping và cost volume

> CVV2 · 024/100 · Correspondence and depth

## Vấn đề nghiên cứu

Flow có displacement lớn khó tìm trong cửa sổ correlation nhỏ; tìm mọi pixel thì đắt. Image pyramids giảm displacement nhưng texture và illumination làm đối chiếu pixel trực tiếp kém bền.

## Vì sao phương pháp tiếp theo xuất hiện?

Coarse-to-fine variational flow dùng image pyramid và optimization. PWC-Net thay ảnh bằng learned feature pyramid, warp target feature bằng flow hiện tại rồi xây cost volume nhỏ. RAFT sau này giữ all-pairs evidence để tránh lỗi coarse đã xóa mất vật nhỏ.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Ở mỗi level, upsample flow level trước và warp F2 về F1 bằng bilinear sampling. Correlation trong radius r tạo (2r+1)^2 channels cho mỗi pixel. Flow estimator dự đoán residual; context network dilated convolutions mở receptive field. Warp tạo phép lấy mẫu khả vi theo flow nhưng không sửa được điểm bị che khuất.

```math
C^l(x,d)=\langle F_1^l(x),F_2^l(x+d+\uparrow f^{l+1}(x))\rangle,\quad f^l=\uparrow f^{l+1}+\Delta f^l
```

Chi phí cost volume local là O(HW r² C). Coordinate của grid_sample thường ở [-1,1], còn flow ở pixels; align_corners và padding là hai nguồn lỗi implementation. Train dùng multi-scale flow loss, không nhầm photometric loss tự giám sát. EPE trung bình có thể giấu lỗi nhỏ ở foreground đi nhanh.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Optical flow: pyramid, warping và cost volume](../../docs/assets/papers-v2/cvv2-024.webp)

*Hình gốc · Figure 3 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/1709.02371#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc Figure so sánh coarse-to-fine với PWC; mỗi level có warping rồi correlation, tránh đọc nhầm là correlation tính trên hai feature chưa căn chỉnh.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab warp một ramp bằng grid_sample để kiểm tra quy ước tọa độ, một prerequisite trước khi làm PWC hay self-supervised depth.

Chạy: `python examples/cvv2/024-pwc-net.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.arange(5.).view(1,1,1,5).expand(1,1,3,5)
yy,xx=torch.meshgrid(torch.linspace(-1,1,3),torch.linspace(-1,1,5),indexing='ij')
grid=torch.stack((xx+2/4,yy),-1)[None]
y=F.grid_sample(x,grid,align_corners=True,padding_mode='border')
assert torch.allclose(y[0,0,1],torch.tensor([1.,2.,3.,4.,4.]))
print('sample x+1:',y[0,0,1].tolist())
```

## Câu hỏi và ablation cần tự trả lời

Tăng radius so với thêm một pyramid level: cái nào giữ được vật nhỏ? Kiểm tra warp chiều forward/backward bằng translation một pixel, không dùng ảnh ngẫu nhiên để đo accuracy.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1709.02371)
- [PDF gốc](https://arxiv.org/pdf/1709.02371)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-flow](../../projects/cv-flow/README.md) và chạy [notebook từng bước](../../projects/cv-flow/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
