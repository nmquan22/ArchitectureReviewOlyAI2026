# Learning RAW-to-RGB: packing Bayer và camera pipeline

> CVV2 · 051/100 · Computational photography and perception

## Vấn đề nghiên cứu

Ảnh sRGB đã qua ISP, gamma và compression làm mất thông tin sensor. Trong cực thiếu sáng, denoise/enhance sRGB không lấy lại được tín hiệu RAW đã bị pipeline camera làm sai.

## Vì sao phương pháp tiếp theo xuất hiện?

Traditional ISP tách white balance, demosaic, denoise, color transform và tone mapping. Learning to See in the Dark học RAW→RGB từ short-exposure RAW đến long-exposure reference, cho network xử lý noise và ISP jointly.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Bayer RAW được black-level subtraction, normalize và pack 2×2 thành4 channels; nhân exposure ratio để đưa range gần reference. U-Net tạo RGB, pixel shuffle/upsampling về full resolution. RAW packing phụ thuộc CFA pattern và camera; Sony/Fuji trong paper không có cùng layout. Paired long exposure có thể bị motion nên capture protocol quan trọng.

```math
X_{packed}=\operatorname{Pack}_{CFA}((RAW-black)/(white-black))\cdot r,\quad \hat I=f_\theta(X_{packed})
```

Exposure ratio không phải “tăng brightness tùy ý”: phải cùng units và avoid clipping. Camera-specific color response gây domain gap; model cùng sensor không tự generalize sensor khác. PSNR cần aligned long-exposure target, cùng color space/tone mapping. Network có thể hallucinate texture khi photons quá ít.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Learning RAW-to-RGB: packing Bayer và camera pipeline](../../docs/assets/papers-v2/cvv2-051.webp)

*Hình gốc · Figure 3 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/1805.01934#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình ISP truyền thống so với learned pipeline và RAW packing; theo thông tin nào nằm trong RAW trước khi biến thành sRGB.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab Bayer packing bằng slicing và inverse, giữ layout RGGB được khai báo explicit.

Chạy: `python examples/cvv2/051-raw-isp.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
raw=torch.arange(64.).reshape(1,1,8,8)
packed=torch.cat([raw[:,:,0::2,0::2],raw[:,:,0::2,1::2],raw[:,:,1::2,0::2],raw[:,:,1::2,1::2]],1)
out=torch.empty_like(raw)
for k,(a,b) in enumerate([(0,0),(0,1),(1,0),(1,1)]):out[:,:,a::2,b::2]=packed[:,k:k+1]
assert torch.equal(raw,out)
print('RGGB packed:',tuple(packed.shape))
```

## Câu hỏi và ablation cần tự trả lời

Train một camera/test camera khác; kiểm tra black-level offset và exposure ratio errors. So RAW model với sRGB model cùng captured scenes, không dùng data khác để kết luận.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1805.01934)
- [PDF gốc](https://arxiv.org/pdf/1805.01934)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-restoration](../../projects/cv-restoration/README.md) và chạy [notebook từng bước](../../projects/cv-restoration/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
