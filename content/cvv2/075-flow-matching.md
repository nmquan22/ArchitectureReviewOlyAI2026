# Flow matching: học vector field thay denoising chain

> CVV2 · 075/100 · Generative modeling

## Vấn đề nghiên cứu

Continuous normalizing flows cần học vector field, nhưng maximum likelihood thường phải integrate ODE và divergence trong training. Muốn objective regression trực tiếp, không mô phỏng cả trajectory mỗi batch.

## Vì sao phương pháp tiếp theo xuất hiện?

Diffusion score objectives → Flow Matching hồi quy conditional vector fields trên probability paths đã chọn. Conditional FM có gradient tương đương marginal FM dưới assumptions paper, cho train bằng sampled endpoints/time. OT-like straight conditional paths đơn giản hơn diffusion paths ở nhiều settings.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Chọn base x0 và data x1, sample t; construct x_t theo conditional path và target velocity u_t. Network vθ(x_t,t) minimize MSE. Sampling integrate ODE dx/dt=vθ từ base tới data. Independent endpoint pairing tạo conditional straight lines nhưng marginal learned flow trajectories không nhất thiết thẳng; đây là distinction quan trọng.

```math
x_t=(1-t)x_0+tx_1,\quad u_t=x_1-x_0,\quad L_{CFM}=\mathbb E\|v_\theta(x_t,t)-u_t\|^2
```

OT path wording không tự có nghĩa minibatch endpoints đã được optimal-transport matched. Direction time convention có thể ngược diffusion libraries; document base/data rõ. Few-step quality phụ thuộc curvature/solver và model error. Lab straight path target velocities, không numerical generation.

<!-- OWN_FLOW_START -->
## Sơ đồ cơ chế để đối chiếu

![Sơ đồ giải thích tự vẽ: Flow matching: học vector field thay denoising chain](../../docs/assets/flows-v2/cvv2-075.svg)

*Sơ đồ giải thích tự vẽ từ cơ chế trong bài. Các nhánh train/inference cần đọc cùng phần mô tả và hình paper phía dưới.*
<!-- OWN_FLOW_END -->

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Flow matching: học vector field thay denoising chain](../../docs/assets/papers-v2/cvv2-075.webp)

*Hình gốc · Figure 2 · trang PDF 6. [Mở PDF nguồn](https://arxiv.org/pdf/2210.02747#page=6). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình conditional fields so diffusion/OT paths: đọc các mũi tên velocity theo t, không nhầm score vector với velocity vector.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab conditional FM objective và endpoint algebra; train một velocity MLP một backward step.

Chạy: `python examples/cvv2/075-flow-matching.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x0=torch.randn(16,2);x1=torch.randn(16,2)+2;t=torch.rand(16,1);xt=(1-t)*x0+t*x1;target=x1-x0
net=nn.Sequential(nn.Linear(3,32),nn.SiLU(),nn.Linear(32,2));loss=F.mse_loss(net(torch.cat([xt,t],-1)),target);loss.backward()
assert torch.allclose(x0+target,x1,atol=1e-6)
print('conditional velocity loss:',loss.item())
```

## Câu hỏi và ablation cần tự trả lời

Compare independent vs minibatch OT pairing, plot trajectory curvature và NFE-quality. Giải1D Gaussian transport analytic để kiểm tra sign và endpoint convention.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2210.02747)
- [PDF gốc](https://arxiv.org/pdf/2210.02747)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-generation](../../projects/cv-generation/README.md) và chạy [notebook từng bước](../../projects/cv-generation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
