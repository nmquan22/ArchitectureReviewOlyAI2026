# Scene text rectification RARE→ASTER: thin-plate splines và recognition gradients

> CVV2 · 082/100 · OCR and document structure

## Vấn đề nghiên cứu

Recognition thường giả thiết chữ gần ngang. Perspective, cong và baseline nghiêng khiến cùng character sequence chiếm vị trí rất khác trên feature grid; resize thẳng crop có thể làm distortion nặng hơn.

## Vì sao phương pháp tiếp theo xuất hiện?

CNN+sequence recognizer → RARE spatial transformer rectification bằng thin-plate splines; ASTER mở rộng flexible rectification/attention recognition. Bài dùng hình gốc RARE (2016) làm nền, không gắn nhãn hình đó là kiến trúc ASTER. Rectifier học từ recognition loss thay vì cần control-point annotations cho mọi ảnh.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Localization network dự đoán fiducial points trên text boundary. TPS tìm smooth mapping giữa canonical control points và source fiducials; grid generator+bilinear sampler tạo rectified image. Recognizer CNN/sequence attention đọc ảnh đã căn. Gradient recognition truyền qua sampler và TPS về localization. Canonical points initialization giúp tránh folded/degenerate grids; out-of-bound sampling là failure mode thật.

```math
T(p)=a_0+a_xp_x+a_yp_y+\sum_kw_kU(\|p-c_k\|),\quad U(r)=r^2\log r^2
```

Rectification có thể xóa/disort characters nếu localization sai, đặc biệt chữ ngắn, vertical/multi-line và crop thiếu. TPS smooth không bảo đảm bijection; folding tạo character overlap. Word accuracy và normalized edit distance cần stratify regular/irregular text. Gọi recognizer tốt hơn phải giữ training corpora, lexicon và image resolution; lexicon-assisted evaluation khác lexicon-free.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Scene text rectification RARE→ASTER: thin-plate splines và recognition gradients](../../docs/assets/papers-v2/cvv2-082.webp)

*Hình gốc · Figure 1 · trang PDF 1. [Mở PDF nguồn](https://arxiv.org/pdf/1603.03915#page=1). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình RARE có localization/STN, rectified image và sequence recognition. Mở PDF RARE để xem fiducial points/TPS; khi đọc ASTER cần đối chiếu phần flexible rectification và recognizer extension, không suy toàn bộ ASTER từ hình nền này.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab differentiable grid_sample identity và affine-like horizontal warp; TPS solve không được triển khai trong toy. Mục tiêu là thấy recognition loss có gradient về sampling coordinates.

Chạy: `python examples/cvv2/082-aster.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
img=torch.rand(1,1,12,32);yy,xx=torch.meshgrid(torch.linspace(-1,1,12),torch.linspace(-1,1,32),indexing='ij')
grid=torch.stack([xx,yy],-1)[None].requires_grad_();out=F.grid_sample(img,grid,align_corners=True)
assert torch.allclose(out,img,atol=2e-6)
out.square().mean().backward();assert grid.grad.abs().sum()>0
print('rectification-grid gradient norm:',grid.grad.norm().item())
```

## Câu hỏi và ablation cần tự trả lời

Compare no rectifier/affine/TPS cùng recognizer; monitor grid fold rate và outside-image ratio. Train localization từ random vs canonical-init; regular words có bị hại bởi rectifier không?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1603.03915)
- [PDF gốc](https://arxiv.org/pdf/1603.03915)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ocr](../../projects/cv-ocr/README.md) và chạy [notebook từng bước](../../projects/cv-ocr/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
