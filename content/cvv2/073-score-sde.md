# Score-based generation qua stochastic differential equations

> CVV2 · 073/100 · Generative modeling

## Vấn đề nghiên cứu

Discrete diffusion schedules là nhiều lựa chọn rời rạc; cần framework thống nhất các noising processes và sampling bằng stochastic/deterministic solvers.

## Vì sao phương pháp tiếp theo xuất hiện?

Score matching và DDPM → score SDE: forward SDE đưa data tới noise, reverse-time SDE dùng score ∇log p_t, probability-flow ODE có cùng time marginals. Predictor-corrector sampling tách integration và Langevin correction.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Forward drift f và diffusion g xác định process. Train score network từ perturbation kernels nhiều t. Reverse drift chứa −g² score, còn probability-flow ODE dùng −0.5g² score. Direction thời gian phải rõ khi integrate backward; SDE có noise còn ODE deterministic.

```math
dx=[f(x,t)-g(t)^2\nabla_x\log p_t(x)]dt+g(t)d\bar w,\quad dx=[f-\tfrac12g^2\nabla\log p_t]dt
```

ODE cùng marginals không có nghĩa cùng sample path với SDE. Likelihood qua instantaneous change-of-variables cần divergence estimate và integration, không free output của denoiser. Solver tolerances/NFE ảnh hưởng sample quality. Lab score Gaussian analytic cho đúng sign/scaling.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Score-based generation qua stochastic differential equations](../../docs/assets/papers-v2/cvv2-073.webp)

*Hình gốc · Figure 2 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2011.13456#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình data→prior forward SDE và reverse SDE/probability-flow paths. Tách distribution tại thời điểm t với từng trajectory mẫu.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab analytic score và reverse/probability-flow drifts khác nhau hệ số1/2; chưa sampler hoàn chỉnh.

Chạy: `python examples/cvv2/073-score-sde.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.tensor([1.,-2.,.5]);var=torch.tensor(2.);score=-x/var;f=-.5*x;g2=torch.tensor(1.)
reverse=f-g2*score;ode=f-.5*g2*score
assert not torch.allclose(reverse,ode)
print('reverse SDE / probability-flow drift:',reverse.tolist(),ode.tolist())
```

## Câu hỏi và ablation cần tự trả lời

So predictor-only với predictor-corrector cùng NFE; kiểm tra VP/VE SDE units. Dùng1D Gaussian biết nghiệm để validate solver trước images.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2011.13456)
- [PDF gốc](https://arxiv.org/pdf/2011.13456)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
