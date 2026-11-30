# Burst super-resolution: alignment, fusion và subpixel information

> CVV2 · 052/100 · Computational photography and perception

## Vấn đề nghiên cứu

Một burst nhiều ảnh LR chứa subpixel offsets bổ sung spatial samples, nhưng handheld motion, noise và occlusion khiến averaging thẳng tạo blur.

## Vì sao phương pháp tiếp theo xuất hiện?

Single-image SR phải dựa prior để bịa high frequencies. Burst SR khai thác repeated measurements; Deep Burst SR học alignment và attention-based fusion trong feature space trước reconstruction, kết hợp thông tin bổ sung thật từ nhiều RAW frames.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Encode từng frame, estimate alignment với base frame và warp features. Fusion weights theo không gian/channel điều chỉnh reliability; normalized weighted aggregation không phụ thuộc thứ tự support frames nếu base giữ fixed. Decoder tạo high-resolution RGB. Camera RAW processing, exposure và flow conventions là phần của input contract.

```math
F_{fused}(x)=\sum_iw_i(x)W(F_i,F_{i\to base})(x),\quad \sum_iw_i(x)=1
```

Noise độc lập giúp SNR tăng nhưng motion alignment sai gây ghosting. Frames gần như identical không cung cấp subpixel diversity đủ cho SR. Đánh giá burst length, alignment accuracy và real/synthetic burst riêng; inference memory theo frame count. Lab chỉ reliability-weighted fusion đã aligned.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Burst super-resolution: alignment, fusion và subpixel information](../../docs/assets/papers-v2/cvv2-052.webp)

*Hình gốc · Figure 2 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2101.10997#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo per-frame encode/warp, weight prediction và weighted feature fusion. Alignment không phải final image averaging.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab noisy repeated features với một outlier frame, so uniform và inverse-variance weighted fusion.

Chạy: `python examples/cvv2/052-deep-burst.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
s=torch.ones(1,1,8,8);sig=torch.tensor([.02,.03,.4])[:,None,None,None]
frames=s+sig*torch.randn(3,1,8,8);w=(1/sig.square());w=w/w.sum(0,keepdim=True)
fused=(w*frames).sum(0)
assert torch.allclose(w.sum(0),torch.ones_like(w.sum(0)))
print('uniform/weighted MSE:',((frames.mean(0)-s[0])**2).mean().item(),((fused-s[0])**2).mean().item())
```

## Câu hỏi và ablation cần tự trả lời

Giữ noise fixed, thay subpixel offsets và số frames; thêm moving foreground để kiểm tra fusion rejection. So oracle alignment với predicted để tách bottleneck.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2101.10997)
- [PDF gốc](https://arxiv.org/pdf/2101.10997)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-restoration](../../projects/cv-restoration/README.md) và chạy [notebook từng bước](../../projects/cv-restoration/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
