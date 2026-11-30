# Tracking qua association của cả detections confidence thấp

> CVV2 · 031/100 · Motion and temporal reasoning

## Vấn đề nghiên cứu

Một detection score thấp có thể là vật thật bị che, không chỉ false positive. Xóa sớm mọi box thấp làm đứt trajectory và đổi identity khi vật xuất hiện lại.

## Vì sao phương pháp tiếp theo xuất hiện?

SORT kết hợp Kalman với Hungarian, DeepSORT thêm appearance. ByteTrack giữ hai tầng detections: high-score boxes khởi tạo/ghép track trước; low-score boxes chỉ cứu các track chưa ghép. Cải tiến nằm ở association protocol, không yêu cầu một tracking backbone mới.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Predict trạng thái box bằng motion model; stage1 ghép high-score detections với active/lost tracks. Stage2 ghép phần active chưa match với low-score detections theo IoU. Low-score unmatched không tạo track mới. Track lifecycle quản lý tracked/lost/removed; thresholds không được gộp thành một ngưỡng confidence duy nhất.

```math
\mathcal D_h=\{d:s_d>\tau_h\},\quad \mathcal D_l=\{d:\tau_l<s_d\le\tau_h\};\quad C_{ij}=1-\operatorname{IoU}(b_i,d_j)
```

Detector recall, NMS và motion model ảnh hưởng trực tiếp tracker. HOTA/IDF1 phản ánh association tốt hơn chỉ MOTA; cần đo ID switches và fragmentation. Camera motion mạnh hoặc nhiều vật giống nhau ở gần làm IoU thiếu tin cậy. Low-score recovery có lợi khi gắn được vào track có prior, nhưng có thể giữ nhầm false positives nếu motion sai.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Tracking qua association của cả detections confidence thấp](../../docs/assets/papers-v2/cvv2-031.webp)

*Hình gốc · Figure 2 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2110.06864#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình gốc minh họa detections yếu và trajectory đứt; lần theo vật bị che giữa các frames. Chú ý giữ box thấp để ghép khác với cho phép box thấp khởi tạo identity.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab hai-stage assignment với scipy, đặt một vật bị giảm confidence. Ví dụ dùng cost đã biết để tách association khỏi detector.

Chạy: `python examples/cvv2/031-bytetrack.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
from scipy.optimize import linear_sum_assignment
cost=torch.tensor([[.1,.9],[.85,.12]])
scores=torch.tensor([.92,.23]);hi=torch.where(scores>.6)[0];lo=torch.where((scores>.1)&(scores<=.6))[0]
r,c=linear_sum_assignment(cost[:,hi].numpy());pairs=[(int(i),int(hi[j])) for i,j in zip(r,c)]
left=[i for i in range(2) if i not in [a for a,b in pairs]]
r,c=linear_sum_assignment(cost[left][:,lo].numpy());pairs += [(left[i],int(lo[j])) for i,j in zip(r,c)]
assert sorted(pairs)==[(0,0),(1,1)]
print('recovered association:',pairs)
```

## Câu hỏi và ablation cần tự trả lời

Giữ detector fixed, so bỏ/giữ stage2; vẽ IDF1 theo low-score threshold. Đánh giá riêng occlusion và camera movement; không tune nhiều thresholds trên test.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2110.06864)
- [PDF gốc](https://arxiv.org/pdf/2110.06864)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-tracking](../../projects/cv-tracking/README.md) và chạy [notebook từng bước](../../projects/cv-tracking/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
