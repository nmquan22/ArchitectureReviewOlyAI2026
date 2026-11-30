# Selective prediction: answerability, abstention và domain shift

> NLPV2 · 080/100 · Learning, adaptation and optimization

## Vấn đề nghiên cứu

QA model tự tin sai dưới domain shift; always answer không phù hợp khi có thể abstain. Calibration của max softmax source-domain không chắc giữ ở target.

## Vì sao phương pháp tiếp theo xuất hiện?

Confidence threshold on source→selective prediction domain shift, learned calibrator dùng features/predictions trên mixed available data theo paper. Tối ưu risk–coverage trade-off, không chỉ accuracy of answered subset at arbitrary threshold.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Base answer model fixed hoặc trained riêng; confidence/calibrator estimate correctness from output/representation features. Threshold chọn validation để đạt target risk hoặc coverage. At test answer if score≥τ else abstain. Labels availability target/source và shift types phải explicit; calibrator cần evaluate unseen shift.

```math
Coverage(\tau)=P(s\ge\tau),\quad Risk(\tau)=\mathbb E[\mathbf1(\hat y\ne y)|s\ge\tau]
```

Low risk at1% coverage chưa hữu ích; report risk-coverage curve/AURC and operating points. Empty selection denominator guard không nên báo risk0 như success. Calibration không bảo đảm adversarial/OOD uncertainty. Lab empirical curve with synthetic correctness.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Selective prediction: answerability, abstention và domain shift](../../docs/assets/papers-v2/nlpv2-080.webp)

*Hình gốc · Figure 1 · trang PDF 1. [Mở PDF nguồn](https://arxiv.org/pdf/2006.09462#page=1). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình train/calibration/test distributions khác nhau; follow labels nào calibrator được nhìn. Source confidence tốt chưa chứng minh target confidence tốt.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab confidence-ranked cumulative risk and coverage, không claim confidence calibrated.

Chạy: `python examples/nlpv2/080-selective-qa.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
score=torch.tensor([.9,.8,.7,.6,.5]);correct=torch.tensor([1.,0.,1.,1.,0.]);order=score.argsort(descending=True);risk=(1-correct[order]).cumsum(0)/torch.arange(1,6);coverage=torch.arange(1,6)/5
assert risk.shape==coverage.shape
print('risk/coverage:',list(zip(risk.tolist(),coverage.tolist())))
```

## Câu hỏi và ablation cần tự trả lời

Compare MSP, temperature scaling and learned calibrator under unseen shifts. Report coverage at fixed risk và confidence intervals, no test threshold tuning.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2006.09462)
- [PDF gốc](https://arxiv.org/pdf/2006.09462)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
