# Open-world recognition bằng energy và OOD calibration

> CVV2 · 017/100 · Learning under distribution shift

## Vấn đề nghiên cứu

Softmax confidence chỉ so relative logits; một input ngoài phân phối có thể được dự đoán rất tự tin. Energy khai thác absolute logit scale để định nghĩa OOD score.

## Vì sao phương pháp tiếp theo xuất hiện?

Max softmax probability → nhận ra logits cùng dịch vẫn cho confidence y nguyên → log-sum-exp energy giữ thông tin logit magnitude → học margins nếu có outlier exposure hợp lệ.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Energy E(x)=−T logsumexp(logits/T). Theo convention này, in-distribution thường được kỳ vọng energy thấp hơn OOD sau training phù hợp. Score direction và threshold phải nhất quán khi tính AUROC/FPR. Dịch tất cả logits một hằng số làm energy đổi dù softmax không đổi.

```math
E_T(x)=-T\log\sum_c\exp(z_c/T),\quad p(c|x)=\operatorname{softmax}(z/T)
```

Energy không là density của input và không được calibration probability tự động. Benchmark dễ có low-level artifacts làm OOD detection giả cao. Tune threshold trên known validation distribution không đảm bảo reject unknown shifts.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Open-world recognition bằng energy và OOD calibration](../../docs/assets/papers-v2/cvv2-017.webp)

*Hình gốc · Figure 1 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2010.03759#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc distributions của energy thay vì chỉ bar AUROC. Xác định trục score lớn nghĩa OOD hay ID trước khi so ROC curves.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Kiểm tra sự khác nhau giữa softmax invariance và energy dưới common logit shift.

Chạy: `python examples/cvv2/017-energy-ood.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
z=torch.randn(5,4); shifted=z+7
energy=lambda x:-torch.logsumexp(x,dim=-1)
assert torch.allclose(z.softmax(-1),shifted.softmax(-1),atol=1e-6)
assert torch.allclose(energy(shifted),energy(z)-7)
print('energy shift',(energy(shifted)-energy(z)).tolist())
```

## Câu hỏi và ablation cần tự trả lời

So near-OOD và far-OOD riêng. Vì sao thay temperature có thể đổi threshold và ranking trong vài trường hợp?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2010.03759)
- [PDF gốc](https://arxiv.org/pdf/2010.03759)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ood](../../projects/cv-ood/README.md) và chạy [notebook từng bước](../../projects/cv-ood/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
