# Online clustering và optimal transport cho representation

> CVV2 · 004/100 · Representation learning

## Vấn đề nghiên cứu

SwAV học bằng cách dự đoán cluster assignment của một view từ view khác. Vấn đề khó nằm ở assignment không collapse và ở việc cluster labels cũng thay đổi trong lúc train.

## Vì sao phương pháp tiếp theo xuất hiện?

Instance discrimination phân biệt từng ảnh → dùng prototypes để chia sẻ semantic structure → online assignments không cân bằng có thể dồn một cluster → entropy-regularized transport ép marginal gần cân bằng.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Normalize embeddings và prototype vectors, tính similarity [B,K]. Sinkhorn luân phiên chuẩn hóa rows/columns để tạo soft assignments thỏa marginal constraints. Swapped prediction dùng assignment từ view A làm target cho view B. Uniform cluster prior là inductive bias, có thể không khớp natural class imbalance; prototypes không được xem như class labels thật.

```math
Q^*=\arg\max_{Q\mathbf1=r,\ Q^T\mathbf1=c}\langle Q,ZC^T\rangle+\epsilon H(Q),\quad L_{swap}=CE(Q_A,p_B)+CE(Q_B,p_A)
```

Sinkhorn cần positive kernel và numerical stabilization khi logits lớn. Queue hỗ trợ assignment statistics nhưng stale embeddings có thể làm target lệch. Online clustering tránh lưu một index corpus lớn, không loại bỏ chi phí multi-view encoder.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Online clustering và optimal transport cho representation](../../docs/assets/papers-v2/cvv2-004.webp)

*Hình gốc · Figure 1 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2006.09882#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Phân biệt đường tạo assignment không gradient với đường prediction. Theo arrows giữa hai views: target được swap, không phải mỗi view tự phân loại chính assignment của nó.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Kiểm tra transport marginals thay vì báo một score học giả. Đây là bài OT nhỏ dùng cùng phép chuẩn hóa ở nhiều hệ thống matching khác.

Chạy: `python examples/cvv2/004-swav.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
scores=torch.randn(8,4)
Q=torch.exp(scores/.3).T; Q=Q/Q.sum()
for _ in range(20):
    Q=Q/Q.sum(1,keepdim=True)/Q.shape[0]
    Q=Q/Q.sum(0,keepdim=True)/Q.shape[1]
assignment=(Q*8).T
assert torch.allclose(assignment.sum(1),torch.ones(8),atol=1e-3)
print('cluster masses',assignment.sum(0).tolist())
```

## Câu hỏi và ablation cần tự trả lời

Nếu true clusters rất lệch kích thước, balanced assignments có trade-off gì? Thử nonuniform marginal và kiểm tra retrieval thay vì chỉ occupancy đều.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2006.09882)
- [PDF gốc](https://arxiv.org/pdf/2006.09882)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ssl](../../projects/cv-ssl/README.md) và chạy [notebook từng bước](../../projects/cv-ssl/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
