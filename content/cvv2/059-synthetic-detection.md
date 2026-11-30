# Synthetic-image forensics và generalization sang generator mới

> CVV2 · 059/100 · Computational photography and perception

## Vấn đề nghiên cứu

Synthetic image detector dễ học artifacts của generator train rồi fail generator mới hoặc ảnh đã JPEG/resize. Random split cùng generator đánh giá chủ yếu memorization.

## Vì sao phương pháp tiếp theo xuất hiện?

Generator-specific forensics → Wang et al. khảo sát transfer detector train trên một CNN generator, nhấn mạnh data diversity và blur/JPEG augmentation. Phát hiện artifact phải kiểm chứng open-generator, không chỉ real/fake accuracy cùng distribution.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Classifier backbone học real/fake từ ProGAN images và real matched sources trong paper. Augmentations phá các easy cues quá đặc thù, giúp detector dùng cues bền hơn. Frequency analysis là công cụ phân tích artifacts, không tự chứng minh CNN dựa duy nhất high frequencies. Test trên nhiều generator families hoàn toàn held out.

```math
L=-y\log\sigma(f(I))-(1-y)\log(1-\sigma(f(I))),\quad \mathrm{AP}_{unseen}=\mathrm{AP}(f,\mathcal G_{test}\cap\mathcal G_{train}=\emptyset)
```

Kết luận của paper về CNN generators thời đó không là bảo đảm với diffusion hiện đại. Real/fake source mismatch, resolution và metadata leakage cần control. AP và accuracy tại fixed threshold khác calibration; threshold không nên tune từng unseen generator bằng labels test. Lab tạo Fourier feature diagnostic, không detector đủ dùng.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Synthetic-image forensics và generalization sang generator mới](../../docs/assets/papers-v2/cvv2-059.webp)

*Hình gốc · Figure 1 · trang PDF 1. [Mở PDF nguồn](https://arxiv.org/pdf/1912.11035#page=1). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình generators unseen và kết quả transfer chỉ là phạm vi của nghiên cứu đó. Đọc ablation augmentation và dataset diversity trước khi kết luận general detector.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab radial frequency energy summary có tính bất biến phase; cho thấy hai ảnh khác có thể cùng spectral magnitude.

Chạy: `python examples/cvv2/059-synthetic-detection.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(16,16);z=torch.fft.fft2(x);shift=torch.roll(x,3,0)
a=z.abs();b=torch.fft.fft2(shift).abs()
assert torch.allclose(a,b,atol=1e-4)
print('shift changes image, preserves spectrum magnitude:',float((x-shift).abs().mean()))
```

## Câu hỏi và ablation cần tự trả lời

Leave-one-generator-family-out; match real/fake resolution và compression. Kiểm tra detector sau screenshot/JPEG thay vì chỉ ảnh gốc; report AUROC/AP theo generator.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1912.11035)
- [PDF gốc](https://arxiv.org/pdf/1912.11035)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-classification](../../projects/cv-classification/README.md) và chạy [notebook từng bước](../../projects/cv-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
