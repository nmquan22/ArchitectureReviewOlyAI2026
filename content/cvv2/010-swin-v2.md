# Scaling vision backbones: continuous position bias và normalization

> CVV2 · 010/100 · Representation learning

## Vấn đề nghiên cứu

Scaling window transformers làm xuất hiện vấn đề tối ưu và chuyển window resolution, không chỉ thiếu số parameters. SwinV2 sửa normalization, attention magnitude và relative-position bias.

## Vì sao phương pháp tiếp theo xuất hiện?

Tăng model/window theo recipe cũ → activation magnitudes và position tables khó transfer → residual-post-norm và scaled cosine attention → continuous log-spaced coordinates cho relative bias.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Cosine attention normalize Q,K rồi chia learned temperature có chặn để kiểm soát logit scale. Continuous position-bias MLP nhận tọa độ tương đối đã transform log thay vì lookup một bảng chỉ khớp window cũ. Đây là điều kiện để transfer resolution tốt hơn, không làm attention tự bất biến mọi resize.

```math
A_{ij}=\cos(q_i,k_j)/\tau+\operatorname{MLP}(\operatorname{sign}(\Delta_{ij})\log(1+|\Delta_{ij}|))
```

Khi scale compute, memory techniques và data/pretraining có vai trò lớn; không quy mọi gain cho bias MLP. Cosine attention làm scale input không đổi nội dung similarity nhưng temperature vẫn điều khiển entropy và gradient.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Scaling vision backbones: continuous position bias và normalization](../../docs/assets/papers-v2/cvv2-010.webp)

*Hình gốc · Figure 1 · trang PDF 1. [Mở PDF nguồn](https://arxiv.org/pdf/2111.09883#page=1). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc sơ đồ ba thay đổi riêng thay vì coi SwinV2 là chỉ Swin lớn hơn. Với position bias, tìm input coordinate transform và nơi learned MLP xuất scalar theo heads.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Tính attention với continuous relative bias và kiểm tra cosine part bất biến khi nhân Q,K với hệ số dương.

Chạy: `python examples/cvv2/010-swin-v2.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
q=torch.randn(2,4,12); k=torch.randn(2,4,12)
cos=lambda a,b:F.normalize(a,dim=-1)@F.normalize(b,dim=-1).transpose(-1,-2)
assert torch.allclose(cos(q,k),cos(3*q,2*k),atol=1e-6)
pos=torch.arange(4); delta=(pos[:,None]-pos[None,:]).float()
coords=(delta.sign()*torch.log1p(delta.abs()))[...,None]
bias=nn.Sequential(nn.Linear(1,16),nn.ReLU(),nn.Linear(16,1))(coords).squeeze(-1)
attn=(cos(q,k)/.2+bias).softmax(-1)
assert torch.allclose(attn.sum(-1),torch.ones(2,4))
print('attention',attn.shape)
```

## Câu hỏi và ablation cần tự trả lời

Giữ parameter count cố định, chỉ thay attention/bias. Khi đổi window size, bảng bias rời rạc cần interpolation còn continuous bias cần xử lý gì?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2111.09883)
- [PDF gốc](https://arxiv.org/pdf/2111.09883)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-classification](../../projects/cv-classification/README.md) và chạy [notebook từng bước](../../projects/cv-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
