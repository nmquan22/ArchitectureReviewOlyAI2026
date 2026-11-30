# Abductive reasoning: giải thích tốt nhất giữa hai observations

> NLPV2 · 096/100 · Language science and grounded evaluation

## Vấn đề nghiên cứu

Abduction chọn lời giải thích hợp lý cho hai observations, khác deduction suy kết luận chắc chắn từ rules. Nhiều hypotheses có thể đồng thời plausible nên label có uncertainty.

## Vì sao phương pháp tiếp theo xuất hiện?

Abductive NLI/ART đặt hypothesis ở giữa observation trước và sau. Model cần dùng cả hai phía thay vì chỉ đánh next-sentence similarity; task còn có biến thể generation và không chỉ classification.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Encode [O1;H;O2] bằng shared scorer rồi so candidate hypotheses. Công thức Bayesian tách prior hypothesis theo O1 với likelihood O2 nếu H đúng. Với generation, sinh H từ hai observations nhưng likelihood của LM chưa phải calibrated plausibility. Negatives cần causal incompatibility, không chỉ khác từ vựng.

```math
\hat H=\arg\max_HP(H|O_1,O_2)\propto P(O_2|H,O_1)P(H|O_1)
```

Đảo thứ tự observations đổi semantics. Hypothesis-only hoặc O2-only baselines phát hiện shortcuts. Chọn best explanation không xác nhận nó là sự thật ngoài đời; cần human plausibility, ambiguous-label analysis và held-out contexts.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Abductive reasoning: giải thích tốt nhất giữa hai observations](../../docs/assets/papers-v2/nlpv2-096.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1908.05739#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình phân biệt observed events và hidden hypothesis. Cả hai observations được cho sẵn là định nghĩa task, không phải future leakage trong setup này.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab tính posterior từ prior và evidence likelihood tổng hợp, minh họa cách evidence đổi thứ hạng.

Chạy: `python examples/nlpv2/096-abductive.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
prior=torch.tensor([.7,.3]);likelihood=torch.tensor([.1,.9]);posterior=prior*likelihood;posterior/=posterior.sum()
assert posterior.argmax()==1
print('prior/posterior explanation ranking:',prior.tolist(),posterior.tolist())
```

## Câu hỏi và ablation cần tự trả lời

O1-only/O2-only/H-only/full; temporal counterfactuals và multiple valid explanations. Phân tích lexical overlap và calibration khi labels mơ hồ.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1908.05739)
- [PDF gốc](https://arxiv.org/pdf/1908.05739)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-candidates](../../projects/nlp-candidates/README.md) và chạy [notebook từng bước](../../projects/nlp-candidates/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
