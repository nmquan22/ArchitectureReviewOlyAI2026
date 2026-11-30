# Optical flow qua all-pairs correlation và recurrent refinement

> CVV2 · 023/100 · Correspondence and depth

## Vấn đề nghiên cứu

Optical flow cần vector dịch chuyển cho từng pixel, bao gồm vật nhỏ đi xa và textureless regions. Coarse-to-fine có thể làm mất chuyển động của vật nhỏ trước khi refine.

## Vì sao phương pháp tiếp theo xuất hiện?

FlowNet hồi quy trực tiếp; PWC-Net dùng pyramids và warping. RAFT xây all-pairs correlation một lần ở độ phân giải feature cố định, rồi tái sử dụng correlation pyramid qua nhiều bước cập nhật flow. Recurrent update thay thế một chuỗi mạng riêng cho từng scale.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Feature encoder tạo F1,F2 ở 1/8. Tích vô hướng mọi cặp tạo B×H×W×H×W, pooling chỉ hai chiều target để tạo correlation pyramid. Với flow hiện tại, lookup lân cận quanh vị trí dự đoán lấy evidence nhiều scale; ConvGRU dùng context + correlation + flow để xuất residual. Learned convex upsampling khôi phục full resolution, không chỉ bilinear.

```math
C_{ijkl}=\sum_cF^1_{ijc}F^2_{klc},\quad f_{t+1}=f_t+\Delta f_\theta(h_t,\operatorname{lookup}(C,f_t))
```

Loss supervised đặt lên nhiều lần refine với trọng số lớn hơn cho bước sau; flow là pixels, nên resize cần scale cả giá trị vector. Correlation tốn bộ nhớ O((HW)^2) ở feature scale, là giới hạn rõ khi ảnh lớn. Occlusion không có correspondence thật dù cần dự đoán flow; EPE nên báo thêm outlier theo vùng che khuất và motion magnitude. Nhiều iteration hơn không luôn bù được domain shift.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Optical flow qua all-pairs correlation và recurrent refinement](../../docs/assets/papers-v2/cvv2-023.webp)

*Hình gốc · Fig. 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2003.12039#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình kiến trúc có correlation volume nằm ngoài vòng recurrent; lookup truy vấn lại volume, không tính lại toàn bộ features ở mỗi iteration. Tách rõ context encoder với feature encoder hai ảnh.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab dùng implementation torchvision với weights=None, forward cặp ảnh nhỏ và xem danh sách flow qua các iteration. Chưa train nên output không có ý nghĩa chuyển động.

Chạy: `python examples/cvv2/023-raft.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
from torchvision.models.optical_flow import raft_small
model=raft_small(weights=None,progress=False).eval()
x=torch.rand(1,3,128,128)*2-1
with torch.no_grad(): flows=model(x,x,num_flow_updates=2)
assert len(flows)==2 and flows[-1].shape==(1,2,128,128)
print('iterations / flow shape:',len(flows),tuple(flows[-1].shape))
```

## Câu hỏi và ablation cần tự trả lời

So 2/6/12 iterations tại cùng weights; so bilinear và convex upsampling trên biên mỏng; đo memory theo diện tích ảnh. Thiết kế synthetic translation để kiểm tra dấu vector và việc scale khi resize.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2003.12039)
- [PDF gốc](https://arxiv.org/pdf/2003.12039)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-flow](../../projects/cv-flow/README.md) và chạy [notebook từng bước](../../projects/cv-flow/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
