# Video attention: tách tương tác không gian và thời gian

> CVV2 · 036/100 · Motion and temporal reasoning

## Vấn đề nghiên cứu

Full attention trên T×H×W patches có chi phí quadratic rất lớn. Nhưng chỉ spatial attention từng frame không đủ nhận biết thứ tự và chuyển động.

## Vì sao phương pháp tiếp theo xuất hiện?

3D CNN trộn space-time bằng local kernels. TimeSformer khảo sát factorized attention, đặc biệt divided space-time: temporal attention theo vị trí patch rồi spatial attention trong mỗi frame. Factorization đổi inductive bias và compute, không chỉ là implementation khác của cùng full attention.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Patch embedding mỗi frame và position/time embeddings tạo tokens. Temporal attention đọc cùng spatial index qua T frames; spatial attention đọc H×W patches trong mỗi frame. Class token xử lý riêng theo thiết kế block. Một temporal axis theo fixed patch không tự bám vật đang di chuyển; nhiều blocks cần phối hợp spatial-temporal để truyền motion.

```math
\operatorname{Cost}_{full}\sim (TN)^2;\qquad \operatorname{Cost}_{divided}\sim NT^2+TN^2
```

Clip sampling, stride và số temporal views có thể làm benchmark lệch dù cùng backbone. Cần báo video-level protocol và throughput. Frame permutation là stress test để phân biệt appearance bias với temporal reasoning. Lab bỏ class token để cô lập axes.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Video attention: tách tương tác không gian và thời gian](../../docs/assets/papers-v2/cvv2-036.webp)

*Hình gốc · Figure 2 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2102.05095#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình so các attention patterns dùng cùng grid space-time. Xác định một token nhìn các frame khác lúc nào và nhìn điểm không gian khác lúc nào.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab tính số attention entries và dùng attention theo thời gian; đo tỷ lệ theoretical, không gọi đó là speedup thực.

Chạy: `python examples/cvv2/036-timesformer.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
t,n,c=8,16,32
full=(t*n)**2;fact=n*t*t+t*n*n
x=torch.randn(n,t,c);a=nn.MultiheadAttention(c,4,batch_first=True)
y=a(x,x,x,need_weights=False)[0]
assert y.shape==(n,t,c)
print('attention entries full/divided:',full,fact,'ratio',full/fact)
```

## Câu hỏi và ablation cần tự trả lời

Giữ FLOPs, so tăng frames với tăng resolution; thử đảo ngược và shuffle frames. Nếu accuracy không giảm trên dataset action, dataset đang thưởng cue nào?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2102.05095)
- [PDF gốc](https://arxiv.org/pdf/2102.05095)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-video](../../projects/cv-video/README.md) và chạy [notebook từng bước](../../projects/cv-video/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
