# Articulated body geometry: shape, pose và differentiable skinning

> CVV2 · 099/100 · Scientific and structured vision

## Vấn đề nghiên cứu

Human-body reconstruction cần mesh có topology nhất quán và deformations theo pose/shape, không chỉ3D joint coordinates. Naive linear blend skinning tạo joint-collapse/candy-wrapper artifacts.

## Vì sao phương pháp tiếp theo xuất hiện?

Skeleton skinning→SMPL learned shape blend shapes và pose-dependent corrective blend shapes, sau đó linear blend skinning. Compact body parameters cho optimization/regression, anatomy prior tách geometry representation khỏi image estimator.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Template mesh Tbar cộng shape blend B_s(β) và pose corrective B_p(θ) dựa rotation-matrix deviations. Joints J(β) regressed từ shaped mesh; LBS theo kinematic tree và learned weights đưa vertices tới posed mesh. θ gồm joint rotations, βshape coefficients; translation/world camera là transforms riêng. SMPL core không tự dự đoán từ một image.

```math
M(\beta,\theta)=W(\bar T+B_s(\beta)+B_p(\theta),J(\beta),\theta,\mathcal W)
```

Monocular fitting có depth/scale/pose ambiguity; body prior có population/clothing limits. Mesh vertex error sau Procrustes alignment có thể giấu global orientation/scale errors; report protocol. Model assets có license riêng, mini-lab không tải mesh weights. Lab LBS weight normalization/rigid transforms toy.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Articulated body geometry: shape, pose và differentiable skinning](../../docs/assets/papers-v2/cvv2-099.webp)

*Hình gốc · Figure 3 · trang PDF 5. [Mở PDF nguồn](https://files.is.tue.mpg.de/black/papers/SMPL2015.pdf#page=5). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Figure3 theo shape blend, pose correctives và skinning. Những bước này khác network image→parameters; đừng gọi SMPL đơn lẻ là monocular image model.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab two-joint linear blend skinning toy, points homogeneous và weights sums1.

Chạy: `python examples/cvv2/099-smpl.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
v=torch.tensor([[0.,0.,0.,1.],[1.,0.,0.,1.]])
T=torch.eye(4).repeat(2,1,1);T[1,1,3]=1
w=torch.tensor([[1.,0.],[.25,.75]]);trans=torch.einsum('jkl,vl->vjk',T,v);out=(w[:,:,None]*trans).sum(1)
assert torch.allclose(out[:,3],torch.ones(2)) and torch.allclose(out[1,:3],torch.tensor([1.,.75,0.]))
print('toy skinned vertices:',out[:,:3].tolist())
```

## Câu hỏi và ablation cần tự trả lời

LBS with/without pose correctives, evaluate bent joints; report PA/non-PA metrics. Perturb camera scale and body shape separately to expose monocular ambiguity.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://files.is.tue.mpg.de/black/papers/SMPL2015.pdf)
- [PDF gốc](https://files.is.tue.mpg.de/black/papers/SMPL2015.pdf)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
