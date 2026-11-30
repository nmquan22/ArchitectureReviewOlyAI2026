# Anomaly localization bằng Gaussian patch distributions

> CVV2 · 092/100 · Scientific and structured vision

## Vấn đề nghiên cứu

Normal patterns có variability theo vị trí, feature scales có correlation. Distance tới một mean với Euclidean metric bỏ covariance và có thể phạt normal variation sai hướng.

## Vì sao phương pháp tiếp theo xuất hiện?

Global distribution/nearest-memory→PaDiM fit multivariate Gaussian cho patch embeddings ở từng spatial position. Random channel subset giảm dimensionality/covariance cost; đây là location-dependent model, khác PatchCore location-agnostic memory.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Concatenate multi-layer CNN features đã spatially align. Tại mỗi (i,j), estimate mean μ_ij và covariance Σ_ij qua normal images; add regularization trước inverse/factorization. Test Mahalanobis distance tạo map, upsample/smooth theo evaluation recipe. Batch dimension là samples của Gaussian, không dùng covariance across all positions tùy ý.

```math
s_{ij}=\sqrt{(x_{ij}-\mu_{ij})^T(\Sigma_{ij}+\epsilon I)^{-1}(x_{ij}-\mu_{ij})}
```

Cần normal images aligned tương đối; object translation/camera shift làm false alarms. Sample size nhỏ so feature dimension khiến covariance singular, regularization và dimension subset quan trọng. Cholesky solves ổn định hơn explicit inverse. Report image/pixel metrics và threshold ở fixed FPR.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Anomaly localization bằng Gaussian patch distributions](../../docs/assets/papers-v2/cvv2-092.webp)

*Hình gốc · Fig. 2 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2011.08785#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Figure2 có caption ở trên hình; crop lấy đúng CNN features→Gaussian parameters, tránh vùng trắng phía trước caption. Mỗi spatial cell lưu một Gaussian riêng.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab covariance regularization và Mahalanobis bằng Cholesky, kiểm tra normal feature deviation.

Chạy: `python examples/cvv2/092-padim.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(50,8);mu=x.mean(0);center=x-mu;cov=center.T@center/(len(x)-1)+.01*torch.eye(8);L=torch.linalg.cholesky(cov)
q=torch.randn(4,8)-mu;white=torch.linalg.solve_triangular(L,q.T,upper=False);dist=white.square().sum(0).sqrt()
assert torch.isfinite(dist).all()
print('Mahalanobis distances:',dist.tolist())
```

## Câu hỏi và ablation cần tự trả lời

Compare covariance full/diagonal/shrinkage and feature dimension; random translate test image để đo alignment dependence. Same feature encoder khi so PatchCore.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2011.08785)
- [PDF gốc](https://arxiv.org/pdf/2011.08785)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-anomaly](../../projects/cv-anomaly/README.md) và chạy [notebook từng bước](../../projects/cv-anomaly/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
