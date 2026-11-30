# Monocular depth tự giám sát: reprojection, occlusion và scale ambiguity

> CVV2 · 026/100 · Correspondence and depth

## Vấn đề nghiên cứu

Depth từ một ảnh không được xác định duy nhất về scale. Tự giám sát bằng video khai thác camera motion để dựng lại ảnh, nhưng vật di chuyển, occlusion và camera đứng yên phá giả thiết rigid scene.

## Vì sao phương pháp tiếp theo xuất hiện?

Monodepth dùng stereo reconstruction; video self-supervision học cả depth và pose. Monodepth2 chọn minimum reprojection giữa source frames, auto-mask pixel không được giải thích tốt hơn identity, và tính reconstruction ở full resolution cho các depth scales. Ba thay đổi sửa tính chất loss, không cần backbone phức tạp hơn.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Depth D_t và pose T_t→s đưa pixel target qua K⁻¹, sang camera source, rồi chiếu K để sampling I_s. Loss kết hợp SSIM/L1 và edge-aware disparity smoothness. Minimum reprojection loại source bị che; auto-mask so sánh reprojection với identity reconstruction để bỏ vùng không có tín hiệu geometry. Inference chỉ cần depth network.

```math
p_s\sim K T_{t\to s}D_t(p_t)K^{-1}p_t,\quad L_p=\min_s\rho(I_t,\hat I_{s\to t})
```

Monocular scale cần protocol median scaling khi benchmark; đừng báo metric-depth nếu chỉ học video đơn mắt. Auto-mask có thể loại quá nhiều vùng lúc camera gần đứng yên; motion độc lập và rolling shutter còn khó. Evaluation AbsRel/δ1 phải thống nhất crop, depth range và scale alignment.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Monocular depth tự giám sát: reprojection, occlusion và scale ambiguity](../../docs/assets/papers-v2/cvv2-026.webp)

*Hình gốc · Figure 3 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1806.01260#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình/paper minh họa vùng occlusion và reconstruction; đọc kèm công thức minimum và auto-mask. Source ở đây phải là Godard et al. Monodepth2, không phải paper MiDaS về mixing datasets.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab cô lập minimum reprojection và auto-mask trên các photometric costs đã có; không giả vờ đây là pipeline depth hoàn chỉnh.

Chạy: `python examples/cvv2/026-monodepth2.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
reproj=torch.tensor([[.1,.8,.3,.9],[.7,.2,.4,.8]],requires_grad=True)
identity=torch.tensor([[.5,.5,.2,.7],[.6,.6,.3,.9]])
r=reproj.min(0).values; baseline=identity.min(0).values
keep=r<baseline;loss=r[keep].mean();loss.backward()
assert keep.tolist()==[True,True,False,False]
print('valid geometry pixels:',keep.tolist())
```

## Câu hỏi và ablation cần tự trả lời

Bỏ riêng auto-mask rồi minimum reprojection; phân tích camera đứng yên và vật đi cùng camera. Dùng gradient image kiểm tra edge-aware smoothness có bảo toàn depth discontinuity không.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1806.01260)
- [PDF gốc](https://arxiv.org/pdf/1806.01260)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-depth](../../projects/cv-depth/README.md) và chạy [notebook từng bước](../../projects/cv-depth/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
