# Point-set learning và permutation invariance

> CVV2 · 061/100 · 3D geometry and reconstruction

## Vấn đề nghiên cứu

Point cloud là tập không thứ tự, số điểm thay đổi và sampling không đều. CNN grid yêu cầu voxelization gây tốn memory hoặc mất precision; serialize points vào RNN tạo dependence thứ tự không có ý nghĩa.

## Vì sao phương pháp tiếp theo xuất hiện?

Voxel CNN/multi-view projections → PointNet trực tiếp học trên sets. Shared per-point MLP tạo features, symmetric max pooling tạo global descriptor permutation-invariant; segmentation concat global descriptor trở lại từng point. T-Net học alignment là module riêng, không bảo đảm rotation invariance toán học.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Input N×3 đi qua input transform, shared pointwise layers, feature transform, rồi max across N. Classification đọc pooled vector; segmentation đọc [local_i;global]. Max tạo critical-point set: chỉ các points đạt maxima từng channel trực tiếp quyết định global representation. Network vẫn có thể nhạy outliers nếu outlier chiếm maxima.

```math
f(\{x_i\})=\gamma(\max_i\phi(x_i)),\quad L_{reg}=\|I-AA^T\|_F^2
```

Permutation invariance là exact cho symmetric pooling, nhưng neighborhood geometry chưa được học explicit. Rotation augmentation/T-Net không thay group-equivariance. Evaluate point dropout, density shift và unseen rotations, không chỉ ModelNet accuracy. PointNet++ giải giới hạn local structure ở bài kế.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Point-set learning và permutation invariance](../../docs/assets/papers-v2/cvv2-061.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1612.00593#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo shared MLP, max pool và broadcast global feature xuống segmentation branch. T-Net nằm ở input/feature spaces, không phải sorting points.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab shared MLP + max và invariant khi permute points; có head segmentation để thấy equivariance tương ứng.

Chạy: `python examples/cvv2/061-pointnet.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(2,40,3);phi=nn.Sequential(nn.Linear(3,32),nn.ReLU(),nn.Linear(32,64))
h=phi(x);g=h.max(1).values;perm=torch.randperm(40)
assert torch.allclose(g,phi(x[:,perm]).max(1).values)
seg=nn.Linear(128,5)(torch.cat([h,g[:,None].expand(-1,40,-1)],-1))
assert seg.shape==(2,40,5)
print('global / point predictions:',tuple(g.shape),tuple(seg.shape))
```

## Câu hỏi và ablation cần tự trả lời

So max/mean pooling khi thêm outliers; rotate clouds mà không train augmentation. Lấy indices maxima để xem critical points có nằm ở hình học hữu ích không.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1612.00593)
- [PDF gốc](https://arxiv.org/pdf/1612.00593)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-pointcloud](../../projects/cv-pointcloud/README.md) và chạy [notebook từng bước](../../projects/cv-pointcloud/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
