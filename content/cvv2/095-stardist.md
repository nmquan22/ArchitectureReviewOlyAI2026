# Cell instance segmentation qua star-convex polygons

> CVV2 · 095/100 · Scientific and structured vision

## Vấn đề nghiên cứu

Touching cells/nuclei cùng class khiến semantic mask components gộp instances. Mask R-CNN phải predict nhiều masks và có cost cho tiny crowded objects; shape prior có thể hiệu quả hơn.

## Vì sao phương pháp tiếp theo xuất hiện?

Semantic foreground + watershed→StarDist per-pixel star-convex polygons. Mỗi candidate center dự đoán object probability và radial distances tới boundary; NMS chọn polygons, tách identity ngay từ representation.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

For fixed ray directions θ_k, output r_k≥0 và objectness. Ground-truth ray intersections từ chosen center tới cell boundary; centers gần biên có objectness thấp theo distance transform recipe. Train BCE/objectness + radial regression weighted theo object probability. Inference polygon IoU/NMS suppress duplicate candidates cùng cell. Star-convex assumption giới hạn shape có thể biểu diễn.

```math
p_k=(x+r_k\cos\theta_k,y+r_k\sin\theta_k),\quad r_k\ge0
```

Rays ít làm coarse boundary, rays nhiều tăng outputs; non-star-convex elongated/crescent cells cần alternative representation. Pixel Dice có thể cao dù instance merges nhiều; report instance matching F1/PQ theo IoU thresholds. Resolution and center sampling ảnh hưởng tiny objects. Lab polygon vertices/area.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Cell instance segmentation qua star-convex polygons](../../docs/assets/papers-v2/cvv2-095.webp)

*Hình gốc · Fig. 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/1806.03535#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình rays từ center tới boundary, dense candidate polygons rồi NMS. Objectness center prior khác class foreground mask probability thuần.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab radial polygon vertices và shoelace area, kiểm tra hình tròn xấp xỉ với nhiều rays.

Chạy: `python examples/cvv2/095-stardist.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
k=32;theta=torch.arange(k)*2*torch.pi/k;r=torch.full((k,),3.);xy=torch.stack([r*theta.cos(),r*theta.sin()],1)
area=.5*(xy[:,0]*xy.roll(-1,0)[:,1]-xy[:,1]*xy.roll(-1,0)[:,0]).sum().abs()
assert abs(area.item()-torch.pi*9)<.3
print('star polygon area:',area.item())
```

## Câu hỏi và ablation cần tự trả lời

Vary rays and center threshold; compare watershed/StarDist same backbone. Stratify touching/crowded and non-star-convex cells, report merge/split errors.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1806.03535)
- [PDF gốc](https://arxiv.org/pdf/1806.03535)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-instance](../../projects/cv-instance/README.md) và chạy [notebook từng bước](../../projects/cv-instance/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
