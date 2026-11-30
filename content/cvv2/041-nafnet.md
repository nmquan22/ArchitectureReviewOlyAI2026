# Restoration không nonlinear activation: multiplicative gating

> CVV2 · 041/100 · Restoration and inverse imaging

## Vấn đề nghiên cứu

Image restoration cần giữ chi tiết cấp pixel; classification backbones với downsampling mạnh và nhiều nonlinearities không đương nhiên phù hợp. Kiến trúc phức tạp khiến khó biết gain đến từ đâu.

## Vì sao phương pháp tiếp theo xuất hiện?

U-Net/residual restoration → attention-heavy models. NAFNet xây baseline đơn giản rồi thay activation bằng SimpleGate, giữ normalization, simplified channel attention và residual scaling. “Nonlinear Activation Free” không có nghĩa hàm mạng tuyến tính: phép nhân hai nhánh vẫn phi tuyến.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Block normalize features, pointwise expand và depthwise convolution; chia channels thành hai nửa rồi nhân elementwise. Simplified channel attention dùng global pooling + linear projection để rescale. Hai residual branches có learnable beta/gamma thường khởi tạo0 giúp network bắt đầu gần identity. Encoder-decoder phục hồi độ phân giải.

```math
\operatorname{SimpleGate}([X_1,X_2])=X_1\odot X_2,\quad Y=X+\beta F(\operatorname{LN}(X))
```

PSNR cao không bảo đảm perceptual realism; restoration benchmarks cần cùng degradation và crop border. Residual scale0 có nghĩa branch weights có thể nhận gradient0 ở bước đầu trong khi scale học trước. Không nhầm layernorm channels với BatchNorm trên batch nhỏ. Lab cô lập gate và residual initialization.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Restoration không nonlinear activation: multiplicative gating](../../docs/assets/papers-v2/cvv2-041.webp)

*Hình gốc · Fig. 2 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2204.04676#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc block architecture và tìm SimpleGate, simplified channel attention, residual beta/gamma. Sơ đồ phân loại các restoration architectures trong paper là ngữ cảnh, cần đọc block equations bên cạnh.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab kiểm tra identity ở initialization và gradient của residual scale; chưa dựng full NAFNet.

Chạy: `python examples/cvv2/041-nafnet.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(1,8,8,8);conv=nn.Conv2d(8,16,1);beta=nn.Parameter(torch.zeros(1,8,1,1))
a,b=conv(x).chunk(2,1);y=x+beta*(a*b)
assert torch.equal(x,y)
y.square().mean().backward();assert beta.grad.abs().sum()>0
print('initial residual scale gradient:',beta.grad.norm().item())
```

## Câu hỏi và ablation cần tự trả lời

Ablate GELU vs gate, giữ channel budget và FLOPs; so beta=0/1 initialization. Kiểm tra PSNR theo texture và ringing, không chỉ mean.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2204.04676)
- [PDF gốc](https://arxiv.org/pdf/2204.04676)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-restoration](../../projects/cv-restoration/README.md) và chạy [notebook từng bước](../../projects/cv-restoration/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
