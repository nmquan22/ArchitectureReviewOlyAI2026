# Surface reconstruction với SDF và unbiased opacity conversion

> CVV2 · 068/100 · 3D geometry and reconstruction

## Vấn đề nghiên cứu

NeRF density phù hợp rendering nhưng iso-surface threshold tùy ý, không cho surface geometry sắc ổn định. SDF có zero-level surface rõ nhưng cần kết nối nó với photometric volume rendering.

## Vì sao phương pháp tiếp theo xuất hiện?

Surface rendering implicit khó optimize occlusion, volumetric NeRF geometry mơ hồ. NeuS dùng SDF-based opacity với first-order unbiased surface formulation, học surface từ multi-view images và optional masks.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

SDF network f(x), radiance network c(x,d,n) và gradients normals. Logistic CDF của SDF kết nối với rendering weights; construction xử lý ray-crossing để weights tập trung quanh zero level mà tránh bias của naive density mapping. Eikonal regularization khuyến khích ||∇f||≈1; marching cubes trích f=0 sau train.

```math
S=\{x:f(x)=0\},\quad L_{eik}=\mathbb E_x(\|\nabla f(x)\|_2-1)^2
```

SDF sign convention và near/far clipping quyết định ray behavior. Thin structures, topology, specular/transparent objects vẫn khó; photometric rendering quality không đủ đánh giá surface. Need Chamfer/normal consistency và clean mesh protocol. Lab chỉ eikonal gradient, không thể gọi là NeuS renderer.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Surface reconstruction với SDF và unbiased opacity conversion](../../docs/assets/papers-v2/cvv2-068.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2106.10689#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Paper hình density/surface comparison minh họa geometry ambiguity; đọc thêm SDF→opacity derivation, tránh tự thay bằng sigmoid density tùy ý rồi gọi NeuS.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab autograd lấy SDF normal và eikonal loss, dùng analytic sphere để kiểm chứng.

Chạy: `python examples/cvv2/068-neus.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(50,3,requires_grad=True);sdf=x.norm(dim=-1)-1
n=torch.autograd.grad(sdf.sum(),x,create_graph=True)[0];eik=(n.norm(dim=-1)-1).square().mean()
assert eik<1e-10
print('sphere eikonal loss:',eik.item())
```

## Câu hỏi và ablation cần tự trả lời

Compare naive SDF density với NeuS weights trên analytic sphere; examine surface bias theo sampling interval. Bỏ eikonal và xem normals/mesh thay đổi dù PSNR gần bằng.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2106.10689)
- [PDF gốc](https://arxiv.org/pdf/2106.10689)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
