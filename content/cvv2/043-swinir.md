# Local-window transformer cho image restoration

> CVV2 · 043/100 · Restoration and inverse imaging

## Vấn đề nghiên cứu

Super-resolution và denoising cần interaction vượt kernel nhỏ nhưng phải giữ spatial layout. Transformer classifier thường không có reconstruction path thích hợp.

## Vì sao phương pháp tiếp theo xuất hiện?

SwinIR dùng residual Swin Transformer blocks trong một restoration trunk: shallow conv giữ low-frequency features, nhiều RSTBs học residual deep features, rồi reconstruction head theo task. Shifted windows trao đổi qua biên windows mà không full global attention.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Window partition tạo nhóm tokens M², MHA có relative position bias. Các layers luân phiên shift; attention mask ngăn các vùng bị wrap-around được nối sai. Residual Swin block có convolution và outer skip. SR dùng pixel shuffle, denoising/JPEG artifact reduction thường giữ resolution.

```math
F_{deep}=F_{shallow}+\operatorname{Conv}(\operatorname{RSTB}_{1:K}(F_{shallow})),\quad \hat I=\operatorname{Reconstruct}(F_{deep})
```

MSE/L1 optimizes fidelity, GAN variants đổi trade-off perceptual quality. Chia ảnh thành tiles cần overlap/context do window và conv boundaries; PSNR có thể giảm nếu stitch ngây thơ. Scale factor và degradation kernel định nghĩa task, x4 bicubic không đại diện blind real-world SR.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Local-window transformer cho image restoration](../../docs/assets/papers-v2/cvv2-043.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2108.10257#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình trunk có shallow/deep/reconstruction features, bên dưới là RSTB và Swin layer. Tách các skips ở cấp block và cấp toàn mạng.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab partition/reverse windows để kiểm tra layout trước attention; inverse đúng là invariant cơ bản, không là benchmark SwinIR.

Chạy: `python examples/cvv2/043-swinir.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(2,8,12,6);b,h,w,c=x.shape;m=4
win=x.reshape(b,h//m,m,w//m,m,c).permute(0,1,3,2,4,5).reshape(-1,m*m,c)
y=win.reshape(b,h//m,w//m,m,m,c).permute(0,1,3,2,4,5).reshape_as(x)
assert torch.equal(x,y)
print('window tokens:',tuple(win.shape))
```

## Câu hỏi và ablation cần tự trả lời

So shifted/unshifted windows trên texture dài; kiểm tra tile overlap và seam error. Giữ training data và degradation fixed khi so CNN baseline.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2108.10257)
- [PDF gốc](https://arxiv.org/pdf/2108.10257)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-restoration](../../projects/cv-restoration/README.md) và chạy [notebook từng bước](../../projects/cv-restoration/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
