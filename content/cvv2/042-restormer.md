# High-resolution restoration qua transposed channel attention

> CVV2 · 042/100 · Restoration and inverse imaging

## Vấn đề nghiên cứu

Spatial self-attention trên ảnh megapixel cần N×N weights, quá lớn cho restoration. Local windows giảm cost nhưng hạn chế trao đổi global information.

## Vì sao phương pháp tiếp theo xuất hiện?

Restormer chuyển attention sang channel dimension: MDTA dùng depthwise convolutions đưa local context trước channel-wise attention, rồi GDFN gating tăng khả năng biểu diễn. Đây không phải linearized spatial attention; ma trận attention đổi ý nghĩa.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Q,K,V từ pointwise+depthwise conv. Reshape từng head thành C_head×HW; normalize Q/K theo spatial dimension, tính C_head×C_head attention và nhân V. Learnable temperature điều chỉnh logits. Gated depthwise FFN gồm hai expanded branches, GELU một nhánh rồi nhân. Hierarchical encoder-decoder xử lý các scales.

```math
A=\operatorname{softmax}(\hat Q\hat K^T/\alpha)\in\mathbb R^{C_h\times C_h},\quad Y=A V
```

Cost attention theo HW·C² thay vì (HW)²·C nhưng channel width lớn vẫn đắt. Global channel statistics không tương đương explicit long-range pixel correspondence. Train patch rồi test full image cần memory/normalization nhất quán; degradation mismatch vẫn là giới hạn. Report PSNR/SSIM cùng inference resolution.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: High-resolution restoration qua transposed channel attention](../../docs/assets/papers-v2/cvv2-042.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2111.09881#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo MDTA và GDFN blocks; nhìn kích thước attention map để tránh hiểu channel attention như pixel-to-pixel attention.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab MDTA một head với torch.einsum; xác nhận attention axes là channels.

Chạy: `python examples/cvv2/042-restormer.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(1,12,8,8);q,k,v=nn.Conv2d(12,36,1)(x).chunk(3,1)
q=F.normalize(q.flatten(2),dim=-1);k=F.normalize(k.flatten(2),dim=-1);v=v.flatten(2)
a=(q@k.transpose(-1,-2)).softmax(-1);y=(a@v).reshape_as(x)
assert a.shape==(1,12,12) and y.shape==x.shape
print('channel attention:',tuple(a.shape))
```

## Câu hỏi và ablation cần tự trả lời

So channel attention/local windows cùng memory; bỏ depthwise conv xem local detail. Sweep patch size train và full-resolution test, ghi artifact ở biên tiles.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2111.09881)
- [PDF gốc](https://arxiv.org/pdf/2111.09881)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-restoration](../../projects/cv-restoration/README.md) và chạy [notebook từng bước](../../projects/cv-restoration/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
