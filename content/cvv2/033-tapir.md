# Tracking any point: matching và occlusion-aware refinement

> CVV2 · 033/100 · Motion and temporal reasoning

## Vấn đề nghiên cứu

Track any point khác object tracking: query có thể là một pixel trên vật biến dạng, camera chuyển động và điểm bị che rồi trở lại. Không thể đồng nhất disappearance với hết track.

## Vì sao phương pháp tiếp theo xuất hiện?

Local optical flow tích lũy drift và mất điểm qua occlusion. TAP-Net tìm correspondence theo frame; TAPIR kết hợp per-frame initialization toàn cục với temporal refinement để sửa trajectory và uncertainty. Hai mức suy luận bổ sung nhau.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Query feature từ ảnh/time query đối chiếu feature grids của mọi frame tạo cost volume. Initial stage ước lượng location, occlusion và expected distance. Temporal refinement đọc local correlations quanh trajectory, feature và state để cập nhật jointly. Query time có thể ở giữa video; evaluation chỉ xét vị trí ở frames visible nhưng visibility cũng là target riêng.

```math
\hat p_t=\hat p_t^{(0)}+\sum_k\Delta p_t^{(k)},\quad L=L_{position}+\lambda_oL_{occlusion}+\lambda_uL_{uncertainty}
```

Average Jaccard trong TAP-Vid kết hợp accuracy và occlusion; distance threshold phụ thuộc quy ước resolution. Không báo chỉ L2 trên điểm visible nếu pipeline thất bại reappearance. Correlation memory tăng theo số queries, frames và spatial positions; chunking queries là engineering trade-off. Mini-lab chỉ là soft correspondence initializer.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Tracking any point: matching và occlusion-aware refinement](../../docs/assets/papers-v2/cvv2-033.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2306.08637#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đầu tiên đọc initialization rồi iterative refinement (hai khối có vai trò khác). Theo dõi các đầu location, occlusion, uncertainty; prediction visible không thể suy ra chỉ từ tọa độ.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab tạo feature map có query khớp tại một cell, lấy softargmax tọa độ và confidence; chưa có temporal refinement.

Chạy: `python examples/cvv2/033-tapir.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
f=F.normalize(torch.randn(4,5,16),dim=-1);q=f[2,3]
p=(torch.einsum('hwc,c->hw',f,q)/.03).flatten().softmax(0)
y,x=torch.meshgrid(torch.arange(4.),torch.arange(5.),indexing='ij')
xy=torch.stack([(p*x.flatten()).sum(),(p*y.flatten()).sum()])
assert torch.allclose(xy,torch.tensor([3.,2.]),atol=.1)
print('query localization:',xy.tolist())
```

## Câu hỏi và ablation cần tự trả lời

Thử mất query trong 5 frames rồi xuất hiện lại; so global match với local-only. Phân tích lỗi position và visibility độc lập, kiểm tra quy ước x/y và normalized/pixel coordinates.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2306.08637)
- [PDF gốc](https://arxiv.org/pdf/2306.08637)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-flow](../../projects/cv-flow/README.md) và chạy [notebook từng bước](../../projects/cv-flow/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
