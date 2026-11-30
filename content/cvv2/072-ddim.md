# Diffusion sampling như deterministic trajectory

> CVV2 · 072/100 · Generative modeling

## Vấn đề nghiên cứu

DDPM sampling hàng trăm/nghìn steps chậm. Muốn ít steps hơn mà tái dùng denoiser đã train, thay vì học model khác từ đầu.

## Vì sao phương pháp tiếp theo xuất hiện?

Markov reverse DDPM → DDIM xây family non-Markovian forward processes có cùng training marginals/objective, cho sampling deterministic khi η=0 và chọn subset timesteps. Giảm steps là numerical/trajectory trade-off, không miễn phí quality.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Denoiser dự đoán ε, suy x0hat rồi phối với direction/noise để đến timestep s<t. η điều chỉnh stochastic term σ; η=0 giữ một deterministic mapping cho fixed initial noise. Skipped timesteps phải dùng αbar tại cả t,s, không lặp formula adjacent step một cách ngây thơ.

```math
x_s=\sqrt{\bar\alpha_s}\hat x_0+\sqrt{1-\bar\alpha_s-\sigma^2}\epsilon_\theta+\sigma z
```

Denoiser error tích lũy khác khi skip nhiều; deterministic không bảo đảm inverse chính xác nếu network approximate. So quality vs number of function evaluations, không chỉ steps nếu solver dùng nhiều evaluations/step. Lab oracleε deterministic update.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Diffusion sampling như deterministic trajectory](../../docs/assets/papers-v2/cvv2-072.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2010.02502#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình chain so DDPM/DDIM dependencies; đọc cùng αbar/σ formula để hiểu dùng cùng training objective nhưng sampling trajectory đổi.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab DDIM step với oracle denoiser giữ cùng x0 và direction giữa hai noise levels.

Chạy: `python examples/cvv2/072-ddim.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x0=torch.randn(5);eps=torch.randn(5);at=torch.tensor(.3);as_=torch.tensor(.7)
xt=at.sqrt()*x0+(1-at).sqrt()*eps;xhat=(xt-(1-at).sqrt()*eps)/at.sqrt();xs=as_.sqrt()*xhat+(1-as_).sqrt()*eps
assert torch.allclose(xs,as_.sqrt()*x0+(1-as_).sqrt()*eps)
print('deterministic skipped-step shape:',tuple(xs.shape))
```

## Câu hỏi và ablation cần tự trả lời

Plot quality–NFE cho DDPM/DDIM; fix initial noise để so trajectories. η>0 ảnh hưởng diversity và inversion/reconstruction ra sao?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2010.02502)
- [PDF gốc](https://arxiv.org/pdf/2010.02502)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-generation](../../projects/cv-generation/README.md) và chạy [notebook từng bước](../../projects/cv-generation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
