# Illumination-guided restoration và Retinex decomposition

> CVV2 · 047/100 · Restoration and inverse imaging

## Vấn đề nghiên cứu

Low-light ảnh hưởng cả illumination và noise/color distortion. Chỉ tăng intensity có thể phóng đại corruption; attention cần biết vùng nào thiếu sáng và đáng tin.

## Vì sao phương pháp tiếp theo xuất hiện?

Retinex truyền thống tách reflectance/illumination, thường nhiều stages và assumptions mạnh. Retinexformer kết hợp illumination estimator với illumination-guided transformer trong một framework: prior ánh sáng điều khiển cách restoration features trao đổi.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Illumination estimator nhận ảnh và channel mean prior, tạo illumination map/features, dùng map để có image được light-up. Illumination-guided attention dùng illumination features hướng value/interaction trong IGAB; restoration network loại các distortions đã được khuếch đại. Cần đọc công thức attention của paper, không đơn thuần concat một kênh brightness vào input.

```math
I=R\odot L,\quad I_{lu}=I\odot\hat L,\quad \hat R=\operatorname{Restorer}(I_{lu},F_L)
```

Illumination estimate và reflectance không identifiable duy nhất chỉ từ ảnh; paired reconstruction supervision và architectural bias xác định nghiệm. Cần kiểm tra overexposure vùng đã sáng và color shifts. Synthetic low-light có thể không mô phỏng sensor noise RAW, vì vậy cross-dataset test quan trọng. Lab minh họa gating theo illumination, không hiện thực IG-MSA đầy đủ.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Illumination-guided restoration và Retinex decomposition](../../docs/assets/papers-v2/cvv2-047.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2303.06705#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc illumination estimator, light-up và illumination-guided blocks. Hình gốc và phương trình giúp phân biệt illumination map để tăng sáng với features để hướng attention.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab illumination-guided value gating trong channel attention; nhấn shape compatibility, không claim identical implementation.

Chạy: `python examples/cvv2/047-retinexformer.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(1,8,6,6);illum=torch.sigmoid(torch.randn(1,8,6,6))
q,k,v=nn.Conv2d(8,24,1)(x).chunk(3,1)
q=F.normalize(q.flatten(2),dim=-1);k=F.normalize(k.flatten(2),dim=-1)
a=(q@k.transpose(1,2)).softmax(-1)
y=(a@(v*illum).flatten(2)).reshape_as(x)
assert y.shape==x.shape
print('illumination-guided features:',tuple(y.shape))
```

## Câu hỏi và ablation cần tự trả lời

Bỏ illumination-guided pathway nhưng giữ light-up; so paired dataset với real sensor noise. Đo highlights saturation và shadow SNR, không chỉ toàn ảnh PSNR.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2303.06705)
- [PDF gốc](https://arxiv.org/pdf/2303.06705)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-restoration](../../projects/cv-restoration/README.md) và chạy [notebook từng bước](../../projects/cv-restoration/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
