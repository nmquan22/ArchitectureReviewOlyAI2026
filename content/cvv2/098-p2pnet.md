# Crowd counting như point-set prediction và one-to-one assignment

> CVV2 · 098/100 · Scientific and structured vision

## Vấn đề nghiên cứu

Crowd counting bằng density maps cho tổng count nhưng không định vị từng người rõ; bounding boxes đắt annotation và nhỏ/occluded heads khó box chính xác.

## Vì sao phương pháp tiếp theo xuất hiện?

Density estimation→P2PNet pure point-based set prediction. Fixed reference points nhận offsets và foreground probabilities; Hungarian matching ground-truth points tạo one-to-one supervision, không cần box extent.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Backbone/FPN features feed classification+point regression heads. Reference grid points với multiple anchors/site cho crowded scenes, offsets tạo image coordinates. Matching cost kết hợp class score và Euclidean point distance; unmatched predictions background. Count là number predicted positive points sau threshold, localization metric đo proximity matches.

```math
\hat p_i=p_i^{ref}+\Delta p_i,\quad \hat\pi=\arg\min_\pi\sum_j[\lambda_d\|p_j-\hat p_{\pi(j)}\|_2-\lambda_c\hat s_{\pi(j)}]
```

Low count MAE có thể do false positives/negatives bù nhau; localization precision/recall cần thêm. Scale variation và reference density giới hạn recall nếu ít candidate points vùng crowded. Coordinate normalization/resize phải consistent. Lab Hungarian point assignment, no dense training.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Crowd counting như point-set prediction và one-to-one assignment](../../docs/assets/papers-v2/cvv2-098.webp)

*Hình gốc · Figure 1 · trang PDF 1. [Mở PDF nguồn](https://arxiv.org/pdf/2107.12746#page=1). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình point targets/offsets khác density map và bbox labels. Theo reference points tới predicted points, rồi matching một-một.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab one-to-one matching point predictions vớiGT; duplicate predictions không cùng được thưởng.

Chạy: `python examples/cvv2/098-p2pnet.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
from scipy.optimize import linear_sum_assignment
pred=torch.tensor([[1.,1.],[1.1,1.],[5.,5.],[9.,2.]]);gt=torch.tensor([[1.,1.],[5.,5.]])
cost=torch.cdist(pred,gt);i,j=linear_sum_assignment(cost.numpy())
assert len(i)==2 and len(set(i))==2
print('matched predicted points:',i.tolist(),'unmatched are background')
```

## Câu hỏi và ablation cần tự trả lời

Count MAE/RMSE plus localization F1; vary reference density và thresholds. Stratify crowd density/scale and analyze FP/FN cancellation.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2107.12746)
- [PDF gốc](https://arxiv.org/pdf/2107.12746)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-counting](../../projects/cv-counting/README.md) và chạy [notebook từng bước](../../projects/cv-counting/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
