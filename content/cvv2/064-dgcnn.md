# Dynamic graph convolution và feature-space neighborhoods

> CVV2 · 064/100 · 3D geometry and reconstruction

## Vấn đề nghiên cứu

Euclidean neighbors hữu ích ở early geometry nhưng các bộ phận semantic tương tự có thể ở xa. Fixed graph giới hạn receptive structure trong suốt network.

## Vì sao phương pháp tiếp theo xuất hiện?

PointNet++ fixed spatial grouping → DGCNN EdgeConv recompute kNN trong learned feature space sau mỗi layer. Neighborhood chuyển từ gần geometry sang gần semantics, cho phép dynamic graph aggregation.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Edge feature hθ(x_i,x_j−x_i) concat center và relative neighbor feature, max/aggregate qua kNN. Graph kNN dựa features layer hiện tại, không chỉ coordinates ban đầu. Khi graph đổi, index selection là rời rạc; gradient qua selected edge features nhưng không như differentiable soft all-pair assignment.

```math
x_i^{l+1}=\max_{j\in kNN(x_i^l)}h_\theta(x_i^l,x_j^l-x_i^l)
```

Feature-space neighbors có thể nối nhầm parts nếu feature nhiễu; dynamic grouping tốn distance matrix/search. Translation behavior phụ thuộc center feature có raw coordinates không; không suy invariant chỉ vì có differences. Report accuracy cùng neighbor-search runtime và memory.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Dynamic graph convolution và feature-space neighborhoods](../../docs/assets/papers-v2/cvv2-064.webp)

*Hình gốc · Fig. 3 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/1801.07829#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo EdgeConv blocks và graph recomputation; model diagram tách classification/segmentation heads. Graph không cố định từ input tới output.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab build kNN bằng cdist rồi EdgeConv, loại self-neighbor explicit.

Chạy: `python examples/cvv2/064-dgcnn.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(12,8);dist=torch.cdist(x,x);dist.fill_diagonal_(torch.inf);idx=dist.topk(3,largest=False).indices
center=x[:,None].expand(-1,3,-1);edge=torch.cat([center,x[idx]-center],-1)
y=nn.Sequential(nn.Linear(16,24),nn.ReLU())(edge).max(1).values
assert y.shape==(12,24) and not (idx==torch.arange(12)[:,None]).any()
print('dynamic graph features:',tuple(y.shape))
```

## Câu hỏi và ablation cần tự trả lời

Spatial-only vs recomputed feature kNN; xem neighbor labels ở từng layer. Thêm outliers/density shift, đo cả robustness và distance-search cost.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1801.07829)
- [PDF gốc](https://arxiv.org/pdf/1801.07829)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-pointcloud](../../projects/cv-pointcloud/README.md) và chạy [notebook từng bước](../../projects/cv-pointcloud/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
