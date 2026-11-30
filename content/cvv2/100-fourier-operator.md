# Scientific imaging: Fourier neural operators và function-space learning

> CVV2 · 100/100 · Scientific and structured vision

## Vấn đề nghiên cứu

PDE surrogate không chỉ map một vector fixed-grid sang vector khác: cần học operator giữa functions để dùng nhiều resolutions và solve families of physical systems.

## Vì sao phương pháp tiếp theo xuất hiện?

CNN surrogate fixed grid→Fourier Neural Operator học kernel tích phân trong spectral domain, giữ ít Fourier modes và pointwise local pathway. Discretization-transfer là khả năng theo assumptions/data, không bảo đảm extrapolate mọi grid/physics.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Lift input fields+coordinates thành channels; Fourier layers FFT spatial axes, multiply learned complex weights trên truncated low modes, inverseFFT; cộng pointwise linear transform rồi activation. Projection xuất solution field. Learned weights theo modes chứ không pixels, giúp reuse trên grid khác; high-frequency content bị truncated và nonlinearities tái tạo một phần.

```math
v_{l+1}(x)=\sigma(W_lv_l(x)+\mathcal F^{-1}(R_l(k)\mathcal F(v_l)(k))(x))
```

Periodic boundary assumptions FFT, aliasing và conservation laws cần kiểm tra. Data loss low không bảo đảm PDE residual/long rollout stability; evaluate relativeL2, physical constraints và out-of-distribution coefficients. Grid transfer chỉ meaningful cùng domain/wavenumber interpretation. Lab spectral layer1D, not full PDE dataset.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Scientific imaging: Fourier neural operators và function-space learning](../../docs/assets/papers-v2/cvv2-100.webp)

*Hình gốc · Figure 2 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2010.08895#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Figure2 operator architecture và Fourier layer; low modes có learned transforms, high modes không chứa dense trainable image grid. Pointwise pathway giữ local interactions.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab complex spectral weights trên low modes và local skip, gradient through FFT.

Chạy: `python examples/cvv2/100-fourier-operator.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(2,4,32);z=torch.fft.rfft(x);weight=nn.Parameter(torch.randn(4,6,5,dtype=torch.cfloat)*.1);out=torch.zeros(2,6,17,dtype=torch.cfloat)
out[:,:,:5]=torch.einsum('bik,iok->bok',z[:,:,:5],weight);y=torch.fft.irfft(out,n=32)+nn.Conv1d(4,6,1)(x)
y.square().mean().backward();assert weight.grad is not None
print('Fourier operator layer:',tuple(y.shape))
```

## Câu hỏi và ablation cần tự trả lời

Train grid32/test64 với same physical domain, track high-frequency errors. Add PDE residual/conservation checks and long rollout stress, report resolution transfer separate from parameter extrapolation.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2010.08895)
- [PDF gốc](https://arxiv.org/pdf/2010.08895)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
