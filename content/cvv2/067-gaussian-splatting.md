# 3D Gaussian splatting: projection, visibility và densification

> CVV2 · 067/100 · 3D geometry and reconstruction

## Vấn đề nghiên cứu

NeRF ray marching nhiều samples tốn render time. Explicit primitives có thể rasterize nhanh nhưng cần biểu diễn scene đủ mềm để optimize từ images.

## Vì sao phương pháp tiếp theo xuất hiện?

Point splatting và implicit radiance fields →3D Gaussian Splatting: anisotropic Gaussians mang geometry/opacity/color, project và tile rasterize khả vi; adaptive densification tăng/split primitives nơi còn thiếu reconstruction.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Mỗi Gaussian có center μ, covariance Σ=R S Sᵀ Rᵀ, opacity và spherical-harmonic color. Project covariance bằng camera Jacobian thành ellipse2D; sort theo depth rồi alpha blend theo tiles. Position gradients/size và opacity dẫn clone/split/prune. SfM point cloud khởi tạo scene, không từ ảnh đơn không calibration.

```math
\Sigma=RSS^TR^T,\quad \Sigma_{2D}=JW\Sigma W^TJ^T,\quad C=\sum_i c_i\alpha_i\prod_{j<i}(1-\alpha_j)
```

Real-time tùy resolution, primitive count và hardware. Geometry có thể không physical vì optimizes photometric fit; floaters/transparency artifacts và view extrapolation còn khó. Size memory/primitives và quality nên báo cùng FPS. Lab chỉ positive-definite covariance parameterization, không tile rasterizer.

<!-- OWN_FLOW_START -->
## Sơ đồ cơ chế để đối chiếu

![Sơ đồ giải thích tự vẽ: 3D Gaussian splatting: projection, visibility và densification](../../docs/assets/flows-v2/cvv2-067.svg)

*Sơ đồ giải thích tự vẽ từ cơ chế trong bài. Các nhánh train/inference cần đọc cùng phần mô tả và hình paper phía dưới.*
<!-- OWN_FLOW_END -->

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: 3D Gaussian splatting: projection, visibility và densification](../../docs/assets/papers-v2/cvv2-067.webp)

*Hình gốc · Fig. 2 · trang PDF 5. [Mở PDF nguồn](https://arxiv.org/pdf/2308.04079#page=5). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình pipeline SfM points→Gaussians→project/rasterize→loss, với adaptive density control vòng lại primitive set. Không gọi đó là MLP radiance field.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab covariance SPD từ scale/rotation, tránh học ma trận tùy ý làm ellipse invalid.

Chạy: `python examples/cvv2/067-gaussian-splatting.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
a=torch.randn(3,3);q,_=torch.linalg.qr(a);scale=torch.exp(torch.tensor([-.5,.2,.7]));cov=q@torch.diag(scale.square())@q.T
eig=torch.linalg.eigvalsh(cov)
assert (eig>0).all() and torch.allclose(cov,cov.T,atol=1e-6)
print('Gaussian covariance eigenvalues:',eig.tolist())
```

## Câu hỏi và ablation cần tự trả lời

Disable densification, đo chất lượng theo Gaussian budget; so isotropic/anisotropic covariance. Kiểm tra render từ trajectory xa training và geometry trước khi dùng reconstruction.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2308.04079)
- [PDF gốc](https://arxiv.org/pdf/2308.04079)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
