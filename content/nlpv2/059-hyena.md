# Long convolutions, gating và subquadratic sequence modeling

> NLPV2 · 059/100 · Sequence architectures and memory

## Vấn đề nghiên cứu

Long convolution train parallel nhưng fixed kernel khó content interaction; attention linh hoạt nhưng quadratic. Cần long-range mixing có input-dependent modulation mà không materialize attention matrix.

## Vì sao phương pháp tiếp theo xuất hiện?

Long convolution/SSM→Hyena hierarchy: implicit long convolution filters xen elementwise gates từ input. Higher-order multiplicative interactions thay attention, filters parameterized theo positional coordinates để support long contexts.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Input project ra multiple gating streams và values; short depthwise conv tạo local context. Recurrence theo order: multiply gate rồi long convolution. Implicit filter network với positional embeddings/modulation tạo kernel; FFT convolution tăng hiệu quả. Causal padding và slicing đúng ngăn circular wrap leakage.

```math
z^{n+1}=x^n\odot(h^n*z^n),\quad H=\prod_n\operatorname{Diag}(x^n)\operatorname{Toeplitz}(h^n)
```

Subquadratic operator không có pairwise normalized weights; không so attention map interpretability trực tiếp. FFT overhead và filter generation cần benchmark thực. Long filter không tự giữ exact tokens, quality depends data/task. Lab causal FFT convolution plus gate, not full implicit filter network.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Long convolutions, gating và subquadratic sequence modeling](../../docs/assets/papers-v2/nlpv2-059.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2302.10866#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình hierarchy cho thấy long filters xen gates, khác một convolution lớn cố định. Theo order axis riêng với sequence length axis.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab zero-padding length≥2L−1 và compare direct causal convolution, tránh circular convolution.

Chạy: `python examples/nlpv2/059-hyena.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
u=torch.randn(12);h=torch.randn(12);gate=torch.sigmoid(torch.randn(12));n=32
conv=torch.fft.irfft(torch.fft.rfft(u,n)*torch.fft.rfft(h,n),n)[:12]
direct=torch.stack([(u[:t+1].flip(0)*h[:t+1]).sum() for t in range(12)])
assert torch.allclose(conv,direct,atol=2e-6)
y=gate*conv;print('gated long convolution shape:',tuple(y.shape))
```

## Câu hỏi và ablation cần tự trả lời

Fixed vs implicit filter, order sweep cùng parameter budget; unit impulse test causal behavior. Report throughput at actual length/batch and exact-memory tasks.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2302.10866)
- [PDF gốc](https://arxiv.org/pdf/2302.10866)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
