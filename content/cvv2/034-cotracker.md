# Joint point tracking và tương tác giữa trajectories

> CVV2 · 034/100 · Motion and temporal reasoning

## Vấn đề nghiên cứu

Các điểm trên cùng vật chuyển động có liên hệ; tracker từng điểm độc lập bỏ phí rigid/deformable motion chung và khó suy vị trí điểm bị che.

## Vì sao phương pháp tiếp theo xuất hiện?

TAPIR khai thác ngữ cảnh thời gian cho từng query. CoTracker mô hình hóa tương tác giữa trajectories bằng attention theo space và time; virtual tracks giảm chi phí so với attention mọi cặp điểm trực tiếp. Đây là joint tracking, không phải chỉ batch nhiều independent queries.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Token của mỗi track-time chứa location/flow embedding, visibility và local correlation features. Update transformer trao đổi theo temporal axis và giữa tracks; dự đoán displacement residual. Sliding windows cho clip dài và propagate state; support points bổ sung ngữ cảnh ngay cả khi user chỉ hỏi ít điểm.

```math
\Delta P,\Delta V=\operatorname{UpdateTransformer}(\operatorname{Corr}(F,P),\operatorname{Embed}(P,V));\quad P\leftarrow P+\Delta P
```

Support-grid density thay đổi compute lẫn accuracy, cần ghi khi benchmark. Joint inference có thể truyền nhầm motion giữa hai vật sát nhau; attention không bảo đảm physical grouping. Đánh giá TAP-Vid AJ/occlusion accuracy và performance theo số query. Lab dưới chỉ biểu diễn alternating axes, không có virtual-track optimization.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Joint point tracking và tương tác giữa trajectories](../../docs/assets/papers-v2/cvv2-034.webp)

*Hình gốc · Fig. 3 · trang PDF 5. [Mở PDF nguồn](https://arxiv.org/pdf/2307.07635#page=5). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình update có các trajectories xuyên thời gian và tương tác giữa điểm. Tách axes trước khi đọc attention; virtual/support tracks là ngữ cảnh, không nhất thiết output user yêu cầu.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab attention temporal và point axes trên tensor B×T×N×C, tránh nhầm flatten gây mixing sai batch.

Chạy: `python examples/cvv2/034-cotracker.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
b,t,n,c=1,5,4,16;x=torch.randn(b,t,n,c)
a=nn.MultiheadAttention(c,4,batch_first=True)
y=x.permute(0,2,1,3).reshape(b*n,t,c);y=a(y,y,y,need_weights=False)[0]
y=y.reshape(b,n,t,c).permute(0,2,1,3)
z=y.reshape(b*t,n,c);z=a(z,z,z,need_weights=False)[0].reshape(b,t,n,c)
assert z.shape==x.shape
print('joint trajectory tokens:',tuple(z.shape))
```

## Câu hỏi và ablation cần tự trả lời

Giữ query set cố định, tăng support points; đo AJ và peak memory. Với hai vật ngược hướng, khi nào joint inference gây negative transfer?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2307.07635)
- [PDF gốc](https://arxiv.org/pdf/2307.07635)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-flow](../../projects/cv-flow/README.md) và chạy [notebook từng bước](../../projects/cv-flow/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
