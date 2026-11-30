# Hierarchical point sets: local grouping và sampling density

> CVV2 · 062/100 · 3D geometry and reconstruction

## Vấn đề nghiên cứu

PointNet tổng hợp cả set một lần nên khó nhận local patterns như cạnh, góc và cấu trúc nhiều scales. Sampling density không đều còn làm neighborhood không ổn định.

## Vì sao phương pháp tiếp theo xuất hiện?

Global PointNet → hierarchical set abstraction PointNet++. Sample centroids, group neighborhoods trong metric space, chạy PointNet cục bộ, lặp để mở receptive field. Multi-scale/grouping variants nhắm density variation.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Farthest point sampling chọn coverage; ball query lấy points theo radius, relative coordinates x_j−centroid giữ local geometry. Shared MLP+max gộp neighborhood; set abstraction giảm N tăng C. Segmentation feature propagation dùng inverse-distance interpolation rồi skip features. FPS/ball query rời rạc, không tự học metric.

```math
f_i^{l+1}=\max_{j:\|x_j-x_i\|<r}\phi(f_j^l,x_j-x_i),\quad \tilde f(x)=\frac{\sum_kw_k(x)f_k}{\sum_kw_k(x)}
```

Radius fixed có thể empty/sparse ở vùng xa; kNN fixed count có receptive radius thay đổi. Point padding/duplicate neighbors cần consistent pooling. Evaluate density shift và compute trên actual N; grouping search thường là bottleneck. Lab local grouping, không FPS CUDA đầy đủ.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Hierarchical point sets: local grouping và sampling density](../../docs/assets/papers-v2/cvv2-062.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1706.02413#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình hierarchical set feature learning: sampling/grouping trước PointNet local, rồi feature propagation ở segmentation branch. Phân biệt spatial coordinates với learned features.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab radius neighborhoods quanh centroids và relative-coordinate PointNet aggregation.

Chạy: `python examples/cvv2/062-pointnet-plus.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.rand(30,3);cent=x[[0,8,17]];dist=torch.cdist(cent,x)
mask=dist<.5;rel=x[None]-cent[:,None]
f=nn.Linear(3,16)(rel).masked_fill(~mask[:,:,None],-torch.inf).max(1).values
assert f.shape==(3,16) and torch.isfinite(f).all()
print('neighbors per centroid:',mask.sum(1).tolist())
```

## Câu hỏi và ablation cần tự trả lời

Ball query vs kNN dưới nonuniform sampling; multi-scale grouping có gain từ robustness hay chỉ thêm parameters? Test interpolation khi points ở sparse region.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1706.02413)
- [PDF gốc](https://arxiv.org/pdf/1706.02413)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-pointcloud](../../projects/cv-pointcloud/README.md) và chạy [notebook từng bước](../../projects/cv-pointcloud/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
