# Spatially controlled generation với trainable residual branch

> CVV2 · 078/100 · Generative modeling

## Vấn đề nghiên cứu

Text conditioning không đủ kiểm soát bố cục chính xác như edges, pose hay depth. Fine-tune toàn diffusion backbone với ít paired control data dễ phá khả năng pretrained.

## Vì sao phương pháp tiếp theo xuất hiện?

Prompt-only diffusion → ControlNet thêm trainable copy của encoder blocks, nối qua zero convolutions vào frozen backbone. Zero initialization cho control pathway bắt đầu không làm nhiễu pretrained function, rồi học spatial conditioning.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Condition image qua hint encoder; trainable branch nhận latent/timestep/text và hint, output residuals tại multiple resolutions vào frozen U-Net skips/middle. Zero1×1 conv khởi tạo weights/bias0. Không nhầm “zero conv” là layers không học: nó nhận gradient và dần mở pathway. Control strength là inference hyperparameter.

```math
y=F_{frozen}(x)+Z_{\theta_z}(F_{copy}(x+Z_{\theta_{z0}}(c))),\quad \theta_z(0)=0
```

Điều kiện pose/depth có thể sai hoặc ngoài distribution; backbone có thể ưu tiên text khi conflict. Trainable copy tăng memory, lightweight adapters là hướng khác. Evaluate control adherence cùng image quality; pretrained model/license/data resources cần công khai. Lab gradient zero-conv gates.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Spatially controlled generation với trainable residual branch](../../docs/assets/papers-v2/cvv2-078.webp)

*Hình gốc · Figure 3 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2302.05543#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo frozen original blocks, trainable copy và zero-conv residual connections. Kiến trúc copy không phải concat control map trực tiếp vào text tokens.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab frozen base + zero initialized projection cho residual. Kiểm tra output giữ nguyên lúc đầu nhưng projection nhận gradient.

Chạy: `python examples/cvv2/078-controlnet.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(2,8,4,4);hint=torch.randn_like(x);copy=nn.Conv2d(8,8,3,padding=1);zero=nn.Conv2d(8,8,1)
nn.init.zeros_(zero.weight);nn.init.zeros_(zero.bias);base=x.detach();y=base+zero(copy(hint))
assert torch.equal(y,base)
y.square().mean().backward();assert zero.weight.grad.abs().sum()>0
print('zero projection gradient:',zero.weight.grad.norm().item())
```

## Câu hỏi và ablation cần tự trả lời

Ablate zero-init vs random-init, freeze policy và control strength. Test conflicting text/control và multiple controls, đo compliance thay vì chọn vài ảnh đẹp.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2302.05543)
- [PDF gốc](https://arxiv.org/pdf/2302.05543)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
