# Chống collapse bằng variance–invariance–covariance

> CVV2 · 003/100 · Representation learning

## Vấn đề nghiên cứu

Nếu bỏ negatives và teacher stop-gradient, có thể chống collapse bằng các ràng buộc thống kê trực tiếp không? VICReg tách invariance, variance và covariance thành ba mục tiêu.

## Vì sao phương pháp tiếp theo xuất hiện?

Khớp hai views bằng MSE đơn thuần có nghiệm constant → buộc variance mỗi chiều không quá nhỏ → phạt covariance ngoài đường chéo để giảm redundancy. Mỗi term xử lý một failure mode riêng.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Projector tạo Z,Z′ có shape [B,D]. Invariance đưa positive pair gần nhau. Variance hinge áp lên standard deviation từng dimension qua batch. Covariance được tính sau centering; off-diagonal penalty không bắt diagonal bằng một, khác một số whitening objectives. Với B nhỏ hoặc feature dimension cao, covariance ước lượng nhiễu và rank bị giới hạn.

```math
L=\lambda\mathbb E\|z-z^\prime\|^2+\mu\sum_j\max(0,\gamma-\operatorname{std}(z_j))+\nu\sum_{i\ne j}\operatorname{Cov}(z)_{ij}^2
```

Không nên kết luận covariance bằng0 đồng nghĩa representation semantic: các chiều có thể độc lập nhưng không liên quan downstream. Tăng variance term quá mạnh có thể làm scale feature phình ra; objective phối hợp mới xác định nghiệm hữu ích.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Chống collapse bằng variance–invariance–covariance](../../docs/assets/papers-v2/cvv2-003.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2105.04906#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc từng regularizer nối vào embedding ở đâu. So nhánh invariant loss giữa views với các term thống kê nội bộ một batch để tránh nhầm mọi term đều đo similarity giữa hai ảnh.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Tính ba thành phần bằng PyTorch và kiểm tra collapsed features bị variance penalty. Epsilon trong standard deviation là ổn định số học, không thay thông tin batch.

Chạy: `python examples/cvv2/003-vicreg.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
z=torch.randn(12,8,requires_grad=True); zp=z+.1*torch.randn_like(z)
inv=F.mse_loss(z,zp)
var=(F.relu(1-(z.var(0,unbiased=False)+1e-4).sqrt()).mean()+
     F.relu(1-(zp.var(0,unbiased=False)+1e-4).sqrt()).mean())/2
center=z-z.mean(0); cov=center.T@center/(len(z)-1)
off=cov.square().sum()-cov.diag().square().sum()
loss=25*inv+25*var+off/z.shape[1]; loss.backward()
assert torch.isfinite(z.grad).all(); print(inv.item(),var.item(),off.item())
```

## Câu hỏi và ablation cần tự trả lời

Tạo features constant và features có một chiều bị lặp. Term nào phát hiện mỗi trường hợp? So batch size trong khi giữ effective optimization budget.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2105.04906)
- [PDF gốc](https://arxiv.org/pdf/2105.04906)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ssl](../../projects/cv-ssl/README.md) và chạy [notebook từng bước](../../projects/cv-ssl/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
