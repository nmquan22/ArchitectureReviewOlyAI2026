# Denoising khi cả input lẫn target đều nhiễu

> CVV2 · 049/100 · Restoration and inverse imaging

## Vấn đề nghiên cứu

Denoising thường yêu cầu clean targets, nhưng scientific/medical imaging khó có ảnh sạch chính xác. Nhiều lần đo độc lập cùng scene có thể chỉ đều nhiễu.

## Vì sao phương pháp tiếp theo xuất hiện?

Supervised noisy→clean → Noise2Noise noisy→noisy. Với loss L2 và noise target có kỳ vọng điều kiện bằng tín hiệu sạch, optimum theo kỳ vọng không đổi; không cần target từng mẫu sạch. Trọng tâm là noise statistics, không phải architecture đặc biệt.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Hai observations x=s+n1,y=s+n2 của cùng latent scene; network nhận x và học y. Điều kiện đúng là E[y|x]=E[s|x], thường nhờ target noise zero-mean và độc lập phù hợp. Với L1, median thay mean; Poisson, Monte Carlo rendering cần xử lý thống kê theo loại noise. Pair misalignment phá giả thiết shared signal.

```math
\arg\min_f\mathbb E\|f(x)-y\|^2=\mathbb E[y|x]=\mathbb E[s|x]
```

Noise correlated giữa hai measurements làm network học noise. Clean-looking target qua averaging cũng có motion blur, nên không tự là ground truth tốt. Evaluate với held-out clean/reference khi có; không dùng training pair loss như quality metric. Lab analytic expected minimizer qua nhiều repeated measurements.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Denoising khi cả input lẫn target đều nhiễu](../../docs/assets/papers-v2/cvv2-049.webp)

*Hình gốc · Figure 1 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1803.04189#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình paper so clean/noisy supervision và convergence/results. Đọc cùng điều kiện noise expectation; kiến trúc CNN không phải lý do toán học của equivalence.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab so MSE minimizer noisy targets với clean scalar và cho thấy correlated bias đổi nghiệm.

Chạy: `python examples/cvv2/049-noise2noise.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
s=torch.tensor(2.);target=s+torch.randn(200000)
est=target.mean();biased=(target+.4).mean()
assert abs(est.item()-2)<.02 and abs(biased.item()-2.4)<.02
print('zero-mean / biased optimum:',est.item(),biased.item())
```

## Câu hỏi và ablation cần tự trả lời

Thay zero-mean noise bằng correlated stripe noise; so L1/L2 dưới outlier distribution. Nếu camera fixed-pattern noise được chia sẻ giữa frames, Noise2Noise học gì?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1803.04189)
- [PDF gốc](https://arxiv.org/pdf/1803.04189)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-restoration](../../projects/cv-restoration/README.md) và chạy [notebook từng bước](../../projects/cv-restoration/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
