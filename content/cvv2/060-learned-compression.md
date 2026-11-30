# Neural compression: rate–distortion và hyperprior entropy model

> CVV2 · 060/100 · Computational photography and perception

## Vấn đề nghiên cứu

Neural compression cần giảm bits đồng thời giữ reconstruction. Autoencoder bottleneck nhỏ không đảm bảo bitrate thấp nếu latent distribution khó entropy-code.

## Vì sao phương pháp tiếp theo xuất hiện?

Factorized entropy model giả định các latents độc lập có scale fixed. Scale hyperprior thêm hyperlatent z mô tả local uncertainty của y, để condition entropy model theo nội dung; bits phụ cho z phải được tính vào tổng rate.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Analysis transform x→y; quantization lúc inference, uniform noise relaxation lúc train. Hyper-analysis y→z, encode z trước; hyper-synthesis từ z dự đoán Gaussian scales của y. Arithmetic/range coding cần probability mass tích phân qua quantization bins, không dùng Gaussian density tại một điểm như số bits thực.

```math
L=R_y+R_z+\lambda D(x,\hat x),\quad R_y=\mathbb E[-\log_2p_{\hat y|\hat z}(\hat y|\hat z)]
```

Estimated entropy và actual bitstream size phải phân biệt. Hyperprior chỉ thắng nếu giảm Ry nhiều hơn cost Rz; không được bỏ side-information. PSNR vs MS-SSIM đổi quality trade-off; bpp tính theo original image pixels. Floating-point entropy parameters phải consistent encoder/decoder.

<!-- OWN_FLOW_START -->
## Sơ đồ cơ chế để đối chiếu

![Sơ đồ giải thích tự vẽ: Neural compression: rate–distortion và hyperprior entropy model](../../docs/assets/flows-v2/cvv2-060.svg)

*Sơ đồ giải thích tự vẽ từ cơ chế trong bài. Các nhánh train/inference cần đọc cùng phần mô tả và hình paper phía dưới.*
<!-- OWN_FLOW_END -->

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Neural compression: rate–distortion và hyperprior entropy model](../../docs/assets/papers-v2/cvv2-060.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/1802.01436#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc analysis/synthesis và hyperprior side channel; đường quantized z phải đến decoder trước khi decode y. Rate bao gồm cả hai streams.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab Gaussian bin probability bằng CDF và expected coding cost, tránh density>1 dẫn tới negative bits.

Chạy: `python examples/cvv2/060-learned-compression.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
y=torch.tensor([-1.,0.,2.]);scale=torch.tensor([.5,1.,2.]);normal=torch.distributions.Normal(torch.zeros(3),scale)
p=normal.cdf(y+.5)-normal.cdf(y-.5);bits=-p.clamp_min(1e-9).log2()
assert (bits>=0).all()
print('quantized symbol bits:',bits.tolist())
```

## Câu hỏi và ablation cần tự trả lời

So factorized/hyperprior tại cùng distortion; report actual bpp và estimated bpp gap. Thay uniform-noise relaxation bằng straight-through có bias nào?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1802.01436)
- [PDF gốc](https://arxiv.org/pdf/1802.01436)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
