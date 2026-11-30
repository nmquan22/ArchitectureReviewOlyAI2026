# Diffusion: forward noise và denoising score objective

> CVV2 · 071/100 · Generative modeling

## Vấn đề nghiên cứu

Generative models cần distribution nhiều mode; GAN training đối kháng khó ổn định, autoregressive image modeling tuần tự theo pixels. Diffusion biến việc học distribution thành denoising nhiều noise levels.

## Vì sao phương pháp tiếp theo xuất hiện?

Denoising autoencoders/score matching → DDPM fixed forward Gaussian chain và learned reverse process. Simple noise-prediction objective giúp optimization; reverse sampling nhiều steps là cái giá cho chất lượng và training ổn định.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Forward q(x_t|x0) có closed form qua αbar. Sample t và ε, tạo noisy x_t; U-Net nhận timestep embedding và dự đoán noise. Reverse mean từ εθ, variance theo schedule/design. Khi sampling bắt đầu Gaussian rồi lặp reverse transitions; timestep0/1 handling và variance cuối phải đúng.

```math
x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,\quad L_{simple}=\mathbb E\|\epsilon-\epsilon_\theta(x_t,t)\|^2
```

ε/x0/v parameterization và loss weighting đổi gradient qua SNR levels; đừng trộn sampler formula khác parameterization. FID nhạy sample count/reference/preprocessing, loss denoising thấp không tự là sample quality. Full training compute lớn; mini-lab chỉ algebra noise/x0.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Diffusion: forward noise và denoising score objective](../../docs/assets/papers-v2/cvv2-071.webp)

*Hình gốc · Figure 2 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2006.11239#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình forward/reverse graphical model: forward q cố định, reverse p learned. Hai hướng không dùng cùng transition mean dù cùng noise levels.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab forward noising và x0 recovery với oracle noise, kiểm tra schedule dimensions và numerical scaling.

Chạy: `python examples/cvv2/071-ddpm.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
beta=torch.linspace(.0001,.02,100);abar=(1-beta).cumprod(0);x0=torch.randn(3,4);eps=torch.randn_like(x0);t=torch.tensor([1,30,90]);a=abar[t,None]
xt=a.sqrt()*x0+(1-a).sqrt()*eps;recovered=(xt-(1-a).sqrt()*eps)/a.sqrt()
assert torch.allclose(recovered,x0,atol=1e-6)
print('oracle x0 reconstruction error:',(recovered-x0).abs().max().item())
```

## Câu hỏi và ablation cần tự trả lời

So noise schedules tại fixed training FLOPs; log per-SNR losses và sample metrics. Kiểm tra final reverse step không thêm noise, seed/normalization và image range.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2006.11239)
- [PDF gốc](https://arxiv.org/pdf/2006.11239)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-generation](../../projects/cv-generation/README.md) và chạy [notebook từng bước](../../projects/cv-generation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
