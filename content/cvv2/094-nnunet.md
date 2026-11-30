# 3D medical segmentation như data-driven system configuration

> CVV2 · 094/100 · Scientific and structured vision

## Vấn đề nghiên cứu

Medical segmentation datasets khác voxel spacing, modalities, class sizes và annotation. Chọn U-Net depth/patch size bằng thói quen có thể sai cả physical receptive field và memory budget.

## Vì sao phương pháp tiếp theo xuất hiện?

New decoder/backbone mỗi dataset→nnU-Net auto-configuration theo dataset fingerprint. Không-new-Net nhấn preprocessing, topology, sampling, training và inference policies phối hợp, thay vì gain đến từ một module mới.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Fingerprint gồm image shapes, spacing, modalities và labels; planner chọn target spacing, patch/batch sizes, pooling/kernels cho anisotropy và memory. 2D/3D full-res/low-res cascade candidates theo recipe. Train U-Net với robust sampling/loss/deep supervision và validation model selection; inference sliding-window/ensembling/postprocessing. Bài dựa paper original2018, không tự đồng nhất mọi chi tiết nnU-Net v2 hiện tại.

```math
\operatorname{Plan}=g(\mathrm{spacing,shape,modality,labels,memory}),\quad \mathrm{physical\ FOV}=\mathrm{patch\ size}\odot\mathrm{voxel\ spacing}
```

Resampling masks cần nearest/label-aware strategy, interpolation continuous cho images; scanner/patient leakage làm CV giả cao. Dice không đo topology/small lesions đủ, cần surface/lesion metrics theo task. Auto-config không thay expert kiểm tra modality/labels. Lab physical FOV planning calculation.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: 3D medical segmentation như data-driven system configuration](../../docs/assets/papers-v2/cvv2-094.webp)

*Hình gốc · Fig. 1 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/1809.10486#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình cascade2stages minh họa low-resolution context rồi high-resolution refinement. Đây là một configuration option, không mọi dataset đều phải cascade.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab patch voxel dimensions để đạt physical field-of-view, giữ memory volume explicit.

Chạy: `python examples/cvv2/094-nnunet.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
spacing=torch.tensor([5.,.8,.8]);fov=torch.tensor([100.,160.,160.]);patch=torch.ceil(fov/spacing).long();voxels=int(patch.prod())
assert patch.tolist()==[20,200,200]
print('anisotropic patch / voxels:',patch.tolist(),voxels)
```

## Câu hỏi và ablation cần tự trả lời

Hold architecture fixed, ablate spacing/patch/sampling to quantify pipeline gains. Patient/site-disjoint validation; measure small-object recall and physical boundary errors.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1809.10486)
- [PDF gốc](https://arxiv.org/pdf/1809.10486)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-segmentation](../../projects/cv-segmentation/README.md) và chạy [notebook từng bước](../../projects/cv-segmentation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
