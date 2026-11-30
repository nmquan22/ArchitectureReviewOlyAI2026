# Diffusion priors cho linear inverse problems

> CVV2 · 080/100 · Generative modeling

## Vấn đề nghiên cứu

Inverse problems y=Hx+n có vô số nghiệm; supervised restoration model phải train lại theo measurement operator. Unconditional diffusion prior có thể dùng làm prior chung nếu kết hợp measurement đúng.

## Vì sao phương pháp tiếp theo xuất hiện?

Task-specific denoisers → DDRM dùng pretrained diffusion model và SVD của linear operator để tách measured/unmeasured spectral components. Reverse updates kết hợp noise level với measurement noise để enforce data consistency thích hợp.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

H=UΣVᵀ, chuyển coordinates sang V basis; singular values quyết định component có measurement và noise variance tương ứng. Reverse diffusion updates dùng y/σ và denoiser estimate theo regimes của noise level. Không chỉ denoise rồi overwrite observed pixels cho mọi H. Nonlinear forward operator nằm ngoài formulation gốc.

```math
y=Hx+n,\ H=U\Sigma V^T,\quad \bar y=U^Ty,\ \bar x=V^Tx
```

SVD đắt với arbitrary large H nhưng nhiều operators có structure nhanh. Prior hallucination trong nullspace có thể plausible mà sai facts; data residual chỉ chứng minh measured components. Report PSNR/perceptual quality và ||Hxhat−y|| theo noise model. Lab measurement/nullspace decomposition.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Diffusion priors cho linear inverse problems](../../docs/assets/papers-v2/cvv2-080.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2201.11793#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình diffusion restoration có measurement branch tác động reverse steps. Theo spectral components trong derivation, không thay bằng một mask chung cho mọi inverse operator.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab pseudoinverse và nullspace ambiguity: hai nghiệm khác nhau cùng measurement, minh họa vì sao prior cần thiết.

Chạy: `python examples/cvv2/080-ddrm.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
H=torch.tensor([[1.,0.,0.],[0.,1.,0.]]);y=torch.tensor([.4,.8]);x=torch.linalg.pinv(H)@y
x2=x+torch.tensor([0.,0.,3.])
assert torch.allclose(H@x,y) and torch.allclose(H@x2,y)
print('same measurements, different nullspace:',x.tolist(),x2.tolist())
```

## Câu hỏi và ablation cần tự trả lời

Test denoising/deblurring/inpainting với operator/noise known; compare data residual và fidelity. Thay noise variance estimate sai để xem over/under constraint.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2201.11793)
- [PDF gốc](https://arxiv.org/pdf/2201.11793)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
