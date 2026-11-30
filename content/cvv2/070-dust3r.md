# Geometry không calibration: point maps và global alignment

> CVV2 · 070/100 · 3D geometry and reconstruction

## Vấn đề nghiên cứu

Geometry pipeline cổ điển cần matching, calibrated cameras, triangulation rồi bundle adjustment; textureless regions và weak overlap có thể phá từng bước.

## Vì sao phương pháp tiếp theo xuất hiện?

Explicit geometry estimation stages → DUSt3R jointly regress dense pointmaps cho cặp ảnh trong common coordinate frame, rồi global alignment nhiều pairs. Learned geometric prior giảm yêu cầu intrinsics/poses đầu vào, nhưng vẫn cần align và resolve scale/gauge.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Two image encoders + cross-attentive decoder xuất per-pixel3D pointmap và confidence cho mỗi view, được biểu diễn trong coordinate system chung của pair. Confidence-weighted regression loss học vị trí và reliability. Global optimization aligns pairwise pointmaps thành scene; recover cameras/depth từ structure. Pairwise geometry không tự nhất quán mọi vòng graph.

```math
L=\sum_{v,i}C_i^v\|\hat X_i^v-X_i^v\|-\alpha\log C_i^v,\quad \hat X^{a},\hat X^{b}\in\text{same pair frame}
```

Không calibration input không có nghĩa metric scale xác định từ mọi ảnh. Dataset priors ảnh hưởng OOD geometry, confidence có thể overconfident. Report point accuracy/completeness, camera pose và gauge alignment protocol. Self-captured images có domain gap; raw rendering success không xác nhận physically accurate reconstruction.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Geometry không calibration: point maps và global alignment](../../docs/assets/papers-v2/cvv2-070.webp)

*Hình gốc · Figure 1 · trang PDF 1. [Mở PDF nguồn](https://arxiv.org/pdf/2312.14132#page=1). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình pair input→common-frame pointmaps→downstream geometry. Tách pairwise prediction khỏi global alignment; common pair frame không phải absolute world frame.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab similarity alignment bằng SVD để hiểu gauge/scale giữa pointmaps; không hiện thực DUSt3R network.

Chạy: `python examples/cvv2/070-dust3r.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(30,3);a=torch.randn(3,3);r,_=torch.linalg.qr(a);y=2*x@r+torch.tensor([1.,2.,3.])
xc=x-x.mean(0);yc=y-y.mean(0);u,s,vh=torch.linalg.svd(xc.T@yc);rr=u@vh
scale=s.sum()/xc.square().sum();pred=scale*xc@rr+y.mean(0)
assert torch.allclose(pred,y,atol=2e-5)
print('pointmap alignment scale:',scale.item())
```

## Câu hỏi và ablation cần tự trả lời

Close loops qua3images và đo inconsistency trước/sau alignment. Test unknown intrinsics/extreme overlap, báo scale alignment rõ; confidence threshold trade precision/completeness.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2312.14132)
- [PDF gốc](https://arxiv.org/pdf/2312.14132)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
