# Ghost-free HDR từ nhiều exposure và context alignment

> CVV2 · 053/100 · Computational photography and perception

## Vấn đề nghiên cứu

HDR fusion cần lấy shadows từ long exposure và highlights từ short exposure; vật/camera di chuyển làm ghosting. Cùng brightness không đồng nghĩa cùng exposure-response.

## Vì sao phương pháp tiếp theo xuất hiện?

Alignment pixel/flow dễ sai ở saturation. HDR-Transformer dùng attention và local/global context để gộp thông tin exposure frames, giảm ghosting khi matching yếu. Exposure-normalized inputs và chọn reference frame vẫn quan trọng trước network.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

LDR images được kết hợp với các bản linearized/exposure-adjusted theo input design. Feature alignment/fusion chọn nội dung đáng tin quanh reference; context-aware transformer kết hợp local context với longer-range attention. Output HDR thường train với loss ở tone-mapped domain để không bị highlights chi phối tuyệt đối.

```math
H_i\approx I_i^\gamma/t_i,\quad \mathcal T(H)=\frac{\log(1+\mu H)}{\log(1+\mu)}
```

Gamma approximation không thay thế camera response calibration cho mọi ảnh. Saturated pixels đã mất thông tin; nếu mọi exposure cùng clipped thì không thể recover bằng fusion. Report linear-domain và tone-mapped PSNR/SSIM theo official protocol, inspection moving objects. Lab minh họa exposure reliability weighting.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Ghost-free HDR từ nhiều exposure và context alignment](../../docs/assets/papers-v2/cvv2-053.webp)

*Hình gốc · Fig. 2 · trang PDF 5. [Mở PDF nguồn](https://arxiv.org/pdf/2208.05114#page=5). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc context-aware blocks và các exposure branches; đặt reference frame rõ ràng. Attention weights cho reliability khác flow field xác định correspondence.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab gộp exposure-normalized radiance với weights thấp ở saturation/black; toy camera linear được khai báo.

Chạy: `python examples/cvv2/053-hdr-transformer.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
rad=torch.linspace(.05,2,32);t=torch.tensor([.2,.5,1.])[:,None]
ldr=(t*rad).clamp(0,1);weight=(1-(2*ldr-1).abs()).clamp_min(0)
hat=((weight*ldr/t).sum(0)/weight.sum(0).clamp_min(1e-8))
assert torch.allclose(hat,rad,atol=1e-5)
print('radiance recovery max error:',(hat-rad).abs().max().item())
```

## Câu hỏi và ablation cần tự trả lời

So static/dynamic scenes, tách errors saturation và motion; tone-map metrics có đang giấu radiance bias không? Thử camera-response mismatch thay vì chỉ Gaussian noise.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2208.05114)
- [PDF gốc](https://arxiv.org/pdf/2208.05114)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
