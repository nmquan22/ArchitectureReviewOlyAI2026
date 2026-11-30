# Gaze estimation: eyes, face và screen-coordinate geometry

> CVV2 · 058/100 · Computational photography and perception

## Vấn đề nghiên cứu

Gaze estimation từ webcam phải suy vị trí nhìn dựa mắt, mặt và head pose; pupil position đơn lẻ không đủ vì camera/head movement thay geometry.

## Vì sao phương pháp tiếp theo xuất hiện?

Eye-only appearance models nhạy pose. iTracker kết hợp left/right eye crops, face crop và face-grid vị trí vào multi-branch network để dự đoán gaze trên screen từ thiết bị phổ thông.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

CNN eye branches chia sẻ weights hoặc theo implementation, face branch đưa context pose, face-grid encode bounding position trong image. Fusion MLP xuất2D gaze coordinates. Cropping, left/right identity và screen coordinate convention là input contract; calibration/adaptation theo user có thể tạo setup khác user-independent.

```math
\hat g=\operatorname{MLP}([f_{eye}(E_L);f_{eye}(E_R);f_{face}(F);f_{grid}(G)])
```

Split theo subject/device tránh identity leakage. Screen error cm không so trực tiếp angular error degrees nếu geometry không biết. Eyeglasses, off-axis pose và camera intrinsics là domain shifts. Không gọi face-grid là gaze ground truth; nó chỉ là position cue.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Gaze estimation: eyes, face và screen-coordinate geometry](../../docs/assets/papers-v2/cvv2-058.webp)

*Hình gốc · Figure 1 · trang PDF 1. [Mở PDF nguồn](https://arxiv.org/pdf/1606.05814#page=1). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình mobile data collection giải thích screen geometry và các crops. Đọc cùng architecture để biết input gaze model không phải toàn ảnh webcam đơn thuần.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab fusion branches với nn modules và2D regression, synthetic inputs chỉ kiểm tra interface.

Chạy: `python examples/cvv2/058-itracker.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
eye=nn.Sequential(nn.Flatten(),nn.Linear(3*8*8,16),nn.ReLU());face=nn.Sequential(nn.Flatten(),nn.Linear(3*8*8,16),nn.ReLU())
l=torch.rand(2,3,8,8);r=torch.rand_like(l);f=torch.rand_like(l);grid=torch.rand(2,25)
y=nn.Linear(16*3+25,2)(torch.cat([eye(l),eye(r),face(f),grid],-1))
assert y.shape==(2,2)
print('gaze coordinates:',tuple(y.shape))
```

## Câu hỏi và ablation cần tự trả lời

User-independent vs personalized calibration khác nhau bao nhiêu? Bỏ face/grid từng nhánh; thay eye-crop perturbations để đo preprocessing sensitivity.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1606.05814)
- [PDF gốc](https://arxiv.org/pdf/1606.05814)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-quality](../../projects/cv-quality/README.md) và chạy [notebook từng bước](../../projects/cv-quality/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
