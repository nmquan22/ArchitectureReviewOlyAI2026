# Point-cloud attention với relative spatial encoding

> CVV2 · 063/100 · 3D geometry and reconstruction

## Vấn đề nghiên cứu

Point features cần adaptive local aggregation theo geometry và semantics. Shared MLP+max không học mức quan trọng từng neighbor theo query point.

## Vì sao phương pháp tiếp theo xuất hiện?

PointNet++ local pooling → Point Transformer vector attention. Attention weight theo channel, dùng relative positional encoding trong cả attention generation và values, tạo operator permutation-equivariant cho point sets khi neighborhood được giữ nhất quán.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

kNN neighborhoods; feature projections φ(x_i),ψ(x_j), value α(x_j). Relative position δ(p_i−p_j) đi vào difference-based attention và value. Softmax normalize theo neighbors riêng từng channel. Vector attention khác scalar dot-product MHA; vị trí chỉ thêm ở input không tương đương đưa vào hai pathways này.

```math
y_i=\sum_{j\in N(i)}\operatorname{softmax}_{j}\gamma(\phi(x_i)-\psi(x_j)+\delta(p_i-p_j))\odot(\alpha(x_j)+\delta(p_i-p_j))
```

Neighborhood search chi phí và density biases vẫn tồn tại. Translation-relative positions không cho rotation equivariance tự động. Attention weights không là proof về geometric explanation. Benchmark S3DIS/ShapeNet cần protocol splits và input channels tương thích; RGB normals có thể tạo gains không đến từ operator.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Point-cloud attention với relative spatial encoding](../../docs/assets/papers-v2/cvv2-063.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2012.09164#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc vector subtraction, positional MLP và channel-wise weights trong Figure2. Vùng cắt được mở rộng để giữ đủ ba nhánh φ/ψ,δ,α.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab vector attention local, kiểm tra normalization theo neighbor axis thay vì channel axis.

Chạy: `python examples/cvv2/063-point-transformer.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
n,k,c=5,4,16;query=torch.randn(n,1,c);neighbor=torch.randn(n,k,c);rel=torch.randn(n,k,3)
pos=nn.Linear(3,c)(rel);a=nn.Linear(c,c)(query-neighbor+pos).softmax(1)
y=(a*(neighbor+pos)).sum(1)
assert torch.allclose(a.sum(1),torch.ones(n,c),atol=1e-6)
print('vector attention output:',tuple(y.shape))
```

## Câu hỏi và ablation cần tự trả lời

Ablate relative position ở weight/value riêng; compare scalar/vector attention same budget. Rotate cloud để kiểm tra invariance được claim có thật không.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2012.09164)
- [PDF gốc](https://arxiv.org/pdf/2012.09164)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-pointcloud](../../projects/cv-pointcloud/README.md) và chạy [notebook từng bước](../../projects/cv-pointcloud/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
