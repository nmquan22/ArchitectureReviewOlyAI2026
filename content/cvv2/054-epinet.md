# Light-field depth: epipolar-plane geometry và angular views

> CVV2 · 054/100 · Computational photography and perception

## Vấn đề nghiên cứu

Light field chứa spatial và angular dimensions. Depth từ nhiều views baseline nhỏ cần khai thác epipolar-plane geometry; concat arbitrary views làm mất cấu trúc angular.

## Vì sao phương pháp tiếp theo xuất hiện?

Stereo hai views dùng disparity cost. EPINET chọn các stacks views theo horizontal/vertical/diagonals của angular grid và dùng multi-stream CNN để học epipolar cues rồi fuse. EPI line slope liên hệ disparity là inductive bias trung tâm.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

L(u,v,x,y) là light field4D. Giữ một spatial/angular axis tạo EPI; điểm 3D hiện thành đường có slope theo disparity. Các input streams theo bốn hướng xử lý EPI-consistent view subsets, merge và predict depth/disparity. Augmentation phải preserve view ordering và điều chỉnh disparity khi spatial/angular scale đổi.

```math
L(u,x)=L(0,x+d\,u),\qquad d\propto 1/Z
```

Specularities/occlusions phá brightness constancy và EPI straight-line assumption; small baseline làm subpixel precision quan trọng. HCI benchmark disparity metrics cần giữ valid/cropped regions. Random flip chỉ ảnh mà không flip angular coordinates sẽ tạo labels sai. Lab tạo synthetic EPI slope.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Light-field depth: epipolar-plane geometry và angular views](../../docs/assets/papers-v2/cvv2-054.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1804.02379#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo bốn angular-direction streams tới merge/depth output. Đọc EPI hình trước để hiểu vì sao chọn hướng views chứ không lấy arbitrary set.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab dùng grid_sample mô phỏng nhiều angular views của một 1D signal tại disparity biết trước.

Chạy: `python examples/cvv2/054-epinet.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.linspace(-1,1,32);base=torch.exp(-((x-.1)/.15)**2)
u=torch.arange(-2,3.);coords=x[None,:]+u[:,None]*(2/31)
grid=torch.stack([coords,torch.zeros_like(coords)],-1)[None]
views=F.grid_sample(base.view(1,1,1,32),grid,align_corners=True).squeeze()
assert views.shape==(5,32)
print('EPI peak indices:',views.argmax(1).tolist())
```

## Câu hỏi và ablation cần tự trả lời

Thử angular shuffle như negative control; tăng noise và baseline, xem depth precision. Thiết kế flip augmentation nhất quán cả4 coordinates và disparity sign.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1804.02379)
- [PDF gốc](https://arxiv.org/pdf/1804.02379)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
