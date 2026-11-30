# Interest points và descriptors qua homographic adaptation

> CVV2 · 030/100 · Correspondence and depth

## Vấn đề nghiên cứu

Interest-point detector cần lặp lại dưới thay đổi viewpoint, descriptor cần phân biệt điểm. Gán nhãn keypoints thật khó vì không có định nghĩa tuyệt đối về điểm tốt.

## Vì sao phương pháp tiếp theo xuất hiện?

MagicPoint học corners từ synthetic shapes; domain gap sang ảnh thật lớn. SuperPoint dùng homographic adaptation: warp ảnh nhiều cách, chạy detector, đưa detections về ảnh gốc và aggregate để tạo pseudo-label; sau đó học detector và descriptor chung.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Shared CNN xuất feature stride8. Detector head có 65 channels cho 8×8 subpixel cells cộng dustbin, softmax rồi reshape thành heatmap. Descriptor head cho dense descriptors được normalize; sample ở vị trí keypoints. Loss gồm detector CE hai ảnh và descriptor consistency dùng homography-known correspondences. NMS là inference step riêng.

```math
\bar P(I)=\frac1{N}\sum_kH_k^{-1}P(H_kI),\quad L=L_{det}(I)+L_{det}(I^\prime)+\lambda L_{desc}
```

Homography chỉ mô phỏng planar/projective biến đổi; cảnh 3D có parallax không tuân một homography. Repeatability cao không đủ nếu points nằm cùng đường thẳng; downstream matching và pose cần spatial coverage. Score threshold và NMS radius phải được giữ protocol khi so descriptor.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Interest points và descriptors qua homographic adaptation](../../docs/assets/papers-v2/cvv2-030.webp)

*Hình gốc · Figure 2 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/1712.07629#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo ba giai đoạn synthetic pretraining, homographic adaptation và joint training. Descriptor loss nằm ở giai đoạn cuối; không coi pseudo keypoints là human ground truth.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab thực hiện detector-head pixel shuffle sau softmax và bỏ dustbin, đúng layout 65-way cell classification.

Chạy: `python examples/cvv2/030-superpoint.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
logits=torch.randn(1,65,3,4)
p=logits.softmax(1)[:,:64]
heat=F.pixel_shuffle(p,8)
assert heat.shape==(1,1,24,32)
assert torch.allclose(p.sum(1),1-logits.softmax(1)[:,64])
print('heatmap:',tuple(heat.shape),'max',heat.max().item())
```

## Câu hỏi và ablation cần tự trả lời

NMS radius và top-k thay đổi repeatability ra sao ở cùng detector? So aggregation max/mean khi homographic adaptation; đo pose AUC với cùng middle-end để tách detector và matcher.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1712.07629)
- [PDF gốc](https://arxiv.org/pdf/1712.07629)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-matching](../../projects/cv-matching/README.md) và chạy [notebook từng bước](../../projects/cv-matching/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
