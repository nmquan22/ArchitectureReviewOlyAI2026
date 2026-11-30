# Neural radiance fields và differentiable volume rendering

> CVV2 · 065/100 · 3D geometry and reconstruction

## Vấn đề nghiên cứu

Novel view synthesis cần scene representation cho màu theo vị trí/hướng nhìn và occlusion. Một2D image generator thiếu multi-view geometry nhất quán.

## Vì sao phương pháp tiếp theo xuất hiện?

Multi-plane/voxel scene representations → NeRF implicit continuous radiance field. MLP maps3D position+view direction tới density/color; differentiable volume rendering tích lũy dọc camera rays, học từ posed images mà không cần3D mesh GT.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Camera ray r(t)=o+td sample points. Positional encoding giúp MLP học high-frequency functions. Density σ chỉ phụ thuộc position, color thêm view direction để biểu diễn view-dependent effects. Alpha compositing với transmittance tạo pixel; coarse-to-fine importance sampling tập trung nơi density cao. Poses thường lấy từ SfM, không tự có từ NeRF gốc.

```math
C(r)=\sum_iT_i(1-e^{-\sigma_i\delta_i})c_i,\quad T_i=e^{-\sum_{j<i}\sigma_j\delta_j}
```

Per-scene optimization và nhiều samples/ray khiến train/render chậm. Floaters và geometry ambiguity có thể cho view đẹp nhưng mesh sai. PSNR/SSIM/LPIPS trên held-out views không là geometry validation; unseen camera path xa training dễ fail. Scene động phá static-field assumption.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Neural radiance fields và differentiable volume rendering](../../docs/assets/papers-v2/cvv2-065.webp)

*Hình gốc · Fig. 2 · trang PDF 5. [Mở PDF nguồn](https://arxiv.org/pdf/2003.08934#page=5). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo ray samples → positional MLP → density/color → volume integration → pixel loss. Hướng nhìn đi vào color branch, density không nên thay theo view trong NeRF gốc.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab differentiable volume compositing và kiểm tra weights sum≤1, phần còn lại dành background.

Chạy: `python examples/cvv2/065-nerf.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
sigma=F.softplus(torch.randn(10,requires_grad=True));delta=torch.full((10,),.1);rgb=torch.rand(10,3)
a=1-torch.exp(-sigma*delta);T=torch.cumprod(torch.cat([torch.ones(1),1-a+1e-10]),0)[:-1]
w=T*a;color=(w[:,None]*rgb).sum(0);color.sum().backward()
assert w.sum()<=1.00001
print('rendered color / opacity:',color.tolist(),w.sum().item())
```

## Câu hỏi và ablation cần tự trả lời

Bỏ view direction và positional encoding riêng; report quality và time/ray. Dùng transparent/background scene để kiểm tra alpha compositing và depth ambiguity.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2003.08934)
- [PDF gốc](https://arxiv.org/pdf/2003.08934)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
