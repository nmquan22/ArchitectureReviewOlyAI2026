# Latent generative modeling và autoencoder bottleneck

> CVV2 · 074/100 · Generative modeling

## Vấn đề nghiên cứu

Pixel-space diffusion trả compute cho cả những chi tiết perceptual không cần ở mọi denoising step. Ảnh lớn làm U-Net attention/convolution rất đắt.

## Vì sao phương pháp tiếp theo xuất hiện?

Pixel DDPM → latent diffusion tách perceptual compression và semantic generation. Autoencoder nén ảnh trước; diffusion học latent distribution và decode một lần cuối, cross-attention cung cấp conditioning linh hoạt.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Train autoencoder với reconstruction/perceptual/adversarial và regularization tùy VQ/KL variant. Freeze E,D cho latent diffusion, scale latents theo training statistics. U-Net noise-predict latent z_t; text/layout/image conditions concat hoặc cross-attention. Decoder bottleneck giới hạn detail ngay cả denoiser perfect.

```math
z=E(x),\quad L=\mathbb E\|\epsilon-\epsilon_\theta(z_t,t,c)\|^2,\quad \hat x=D(\hat z_0)
```

Compression factor là quality/compute trade-off; aggressive compression làm mất text/fine structures. Latent scaling mismatch gây sampling lỗi. FID của full model không tách autoencoder ceiling và denoiser; report reconstruction quality và generation separately. Pretrained text/AE là tài nguyên cần ghi rõ.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Latent generative modeling và autoencoder bottleneck](../../docs/assets/papers-v2/cvv2-074.webp)

*Hình gốc · Figure 3 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2112.10752#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Figure3 pixel-space autoencoder hai bên, diffusion ở latent giữa, conditioning qua cross-attention. Autoencoder decoder khác denoising U-Net decoder dù cùng tên decoder.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab VAE reparameterization và latent noising để hiểu E→z_t interface, không full latent diffusion training.

Chạy: `python examples/cvv2/074-latent-diffusion.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
mu=torch.randn(2,4,8,8);logvar=torch.randn_like(mu).clamp(-4,1);z=mu+(.5*logvar).exp()*torch.randn_like(mu)
a=.6;zt=a**.5*z+(1-a)**.5*torch.randn_like(z)
kl=.5*(mu.square()+logvar.exp()-1-logvar).mean()
assert zt.shape==z.shape and kl>=0
print('latent shape / KL:',tuple(z.shape),kl.item())
```

## Câu hỏi và ablation cần tự trả lời

Vary compression factor và fixed NFE; test text/lines để xem information loss. Đo AE reconstruction ceiling trước khi chỉnh denoiser hay sampler.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2112.10752)
- [PDF gốc](https://arxiv.org/pdf/2112.10752)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
