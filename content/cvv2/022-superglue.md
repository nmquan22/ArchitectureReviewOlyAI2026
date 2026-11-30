# Feature assignment bằng graph attention và Sinkhorn transport

> CVV2 · 022/100 · Correspondence and depth

## Vấn đề nghiên cứu

Nearest-neighbor descriptor thường ghép nhiều điểm ảnh A vào cùng một điểm ảnh B, hoặc ép ghép một điểm bị che khuất. Matching cần đồng thời hiểu quan hệ giữa keypoints và quyền được không ghép.

## Vì sao phương pháp tiếp theo xuất hiện?

Ratio test và mutual-nearest là các quy tắc sau descriptor. SuperGlue học một middle-end: graph message passing điều chỉnh descriptor theo ngữ cảnh, sau đó optimal transport giải assignment mềm có dustbin. LoFTR về sau bỏ detector nhưng kế thừa nhu cầu tương tác liên ảnh và xử lý unmatched.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Keypoint encoder trộn tọa độ và detection score vào descriptor. Attention luân phiên self/cross cập nhật hai đồ thị đầy đủ. Similarity S có shape M×N; thêm hàng/cột dustbin cho điểm không có đối ứng. Sinkhorn trên log-space luân phiên chuẩn hóa marginal, khác Hungarian vì là relax entropy có gradient. Inference vẫn lọc mutual match và confidence.

```math
\max_{P\ge0}\langle S,P\rangle+\epsilon H(P)\quad\text{s.t. }P\mathbf1=a,\ P^T\mathbf1=b
```

Ground truth từ depth/camera pose phân biệt matched và unmatched; loss negative log assignment. Marginal của dustbin không giống điểm thường, không được thay bằng ma trận vuông rồi gọi là cùng thuật toán. Cost attention bậc hai theo số keypoints; điểm quá ít làm matcher thiếu thông tin. Metric downstream quan trọng là robust pose, không chỉ matching score.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Feature assignment bằng graph attention và Sinkhorn transport](../../docs/assets/papers-v2/cvv2-022.webp)

*Hình gốc · Figure 3 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1911.11763#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc graph attention trước rồi đến optimal matching. Dustbin nằm ngoài tập keypoints thật; theo dõi vì sao mô hình có thể từ chối match thay vì ép một cạnh.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab Sinkhorn log-space trên ma trận mở rộng minh họa cạnh tranh assignment; marginal đồng đều dưới đây là bài toán transport nhỏ, không tái tạo dustbin marginal chính xác của SuperGlue.

Chạy: `python examples/cvv2/022-superglue.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
z=torch.randn(5,6)
for _ in range(80):
 z=z-torch.logsumexp(z,1,keepdim=True)-torch.log(torch.tensor(5.))
 z=z-torch.logsumexp(z,0,keepdim=True)-torch.log(torch.tensor(6.))
p=z.exp()
assert torch.allclose(p.sum(0),torch.ones(6)/6,atol=1e-5)
assert torch.allclose(p.sum(1),torch.ones(5)/5,atol=1e-5)
print('transport mass:',p.sum().item())
```

## Câu hỏi và ablation cần tự trả lời

Giữ descriptor cố định, thử nearest neighbor / mutual / Sinkhorn; thay số lượng distractors và đo false matches. Vì sao transport làm giảm nhiều-to-one nhưng chưa tự bảo đảm epipolar consistency?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1911.11763)
- [PDF gốc](https://arxiv.org/pdf/1911.11763)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-matching](../../projects/cv-matching/README.md) và chạy [notebook từng bước](../../projects/cv-matching/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
