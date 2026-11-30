# Zero-reference enhancement với differentiable curve estimation

> CVV2 · 046/100 · Restoration and inverse imaging

## Vấn đề nghiên cứu

Paired low/normal-light images khó thu và alignment không hoàn hảo. Enhancement cần tăng exposure mà không làm noise, saturation và color cast nặng hơn.

## Vì sao phương pháp tiếp theo xuất hiện?

Histogram equalization thiếu spatial adaptivity. Zero-DCE học per-pixel curve parameters bằng các no-reference losses: spatial consistency, exposure control, color constancy và illumination smoothness. Không cần ảnh target nhưng vẫn có assumptions về ảnh đẹp.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

DCE-Net xuất nhiều curve maps A_n theo từng pixel/channel. Mỗi iteration áp I←I+A·I·(1−I) với A trong[-1,1]; curve differentiable, monotonic trong miền điều kiện này và giữ range. Exposure loss đặt brightness target ở local regions, không là supervised restoration loss.

```math
I_{n+1}=I_n+A_nI_n(1-I_n),\quad L=\lambda_{spa}L_{spa}+\lambda_{exp}L_{exp}+\lambda_{col}L_{col}+\lambda_{tv}L_{tv}
```

No-reference không đồng nghĩa không prior: exposure target có thể phá ảnh đêm cần giữ tối hoặc ánh sáng màu chủ ý. Curve tăng cả noise trong shadows; clipping mất chi tiết không thể khôi phục. Đánh giá visibility và color/noise, thêm downstream utility nếu cần. Lab chỉ verify curve constraints.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Zero-reference enhancement với differentiable curve estimation](../../docs/assets/papers-v2/cvv2-046.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2001.06826#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo network dự đoán curve parameters rồi iterative LE-curves; mục tiêu losses bao quanh pipeline training, inference chỉ cần curves.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab curve 8 iterations và đạo hàm theo input trên[-1,1] parameters, kiểm tra range/monotonicity số học.

Chạy: `python examples/cvv2/046-zero-dce.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.linspace(0,1,101);a=torch.tensor(.8);y=x.clone()
for _ in range(8):y=y+a*y*(1-y)
assert y.min()>=0 and y.max()<=1 and (y[1:]>=y[:-1]).all()
print('enhanced middle gray:',y[50].item())
```

## Câu hỏi và ablation cần tự trả lời

Thay exposure target và giữ scene type cố định; kiểm tra dark noise. So spatially constant curve với per-pixel curve để tách global tone mapping và local enhancement.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2001.06826)
- [PDF gốc](https://arxiv.org/pdf/2001.06826)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-restoration](../../projects/cv-restoration/README.md) và chạy [notebook từng bước](../../projects/cv-restoration/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
