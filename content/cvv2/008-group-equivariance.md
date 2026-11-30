# Group-equivariant convolution và symmetry có cấu trúc

> CVV2 · 008/100 · Representation learning

## Vấn đề nghiên cứu

Equivariance ràng buộc cách feature biến đổi theo symmetry. Khác augmentation chỉ khuyến khích invariance của output, group convolution giữ một biểu diễn có orientation channels.

## Vì sao phương pháp tiếp theo xuất hiện?

CNN dùng translation weight sharing → augmentation rotation yêu cầu học lặp pattern → group convolution chia sẻ weights trên rotations/reflections → pooling group chỉ khi output thật sự cần invariance.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Với group G, feature có thêm trục orientation. Input transformation T_g phải dẫn tới feature transformation tương ứng, không phải mọi feature giữ nguyên. Group pooling có thể loại thông tin hướng, phù hợp classification nhưng nguy hiểm cho pose hoặc directional decisions. Rotations arbitrary trên grid còn có interpolation errors; bảo đảm chính xác dễ hơn với các đối xứng90 độ.

```math
\Phi(T_gx)=\rho(g)\Phi(x),\quad y_{inv}=\operatorname{Pool}_{g\in G}\Phi(x,g)
```

“Rotation invariant” không tự là thuộc tính tốt: task phân biệt6 và9 hoặc cần orientation sẽ mất signal. G-equivariance cũng khác SE(3)-equivariance trong3D vì representation và group actions khác nhau.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Group-equivariant convolution và symmetry có cấu trúc](../../docs/assets/papers-v2/cvv2-008.webp)

*Hình gốc · Figure 1 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/1602.07576#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Ở p4/p4m feature maps, nhìn đồng thời sự xoay spatial grid và sự hoán vị orientation channels. Chỉ xoay ảnh feature mà bỏ orientation permutation là đọc thiếu action của group.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Demo group averaging tạo invariant classifier trên C4 bằng cùng một conv encoder. Đây là construction invariance, không phải cài đặt đầy đủ group convolution.

Chạy: `python examples/cvv2/008-group-equivariance.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
conv=nn.Conv2d(1,4,3,padding=1)
x=torch.randn(2,1,12,12)
def invariant(z):
    feats=[conv(torch.rot90(z,k,(-2,-1))).mean((-2,-1)) for k in range(4)]
    return torch.stack(feats).mean(0)
a=invariant(x); b=invariant(torch.rot90(x,1,(-2,-1)))
assert torch.allclose(a,b,atol=1e-6)
print('C4 invariant discrepancy',(a-b).abs().max().item())
```

## Câu hỏi và ablation cần tự trả lời

Task nào cần equivariance nhưng không cần invariance? Thiết kế một ví dụ mà group pooling xóa nhãn cần dự đoán.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1602.07576)
- [PDF gốc](https://arxiv.org/pdf/1602.07576)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-classification](../../projects/cv-classification/README.md) và chạy [notebook từng bước](../../projects/cv-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
