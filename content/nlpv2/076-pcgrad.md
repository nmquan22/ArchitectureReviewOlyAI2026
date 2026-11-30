# Multi-task gradient conflict và projection methods

> NLPV2 · 076/100 · Learning, adaptation and optimization

## Vấn đề nghiên cứu

Multi-task shared encoder nhận gradients có thể đối nghịch: bước cải thiện taskA làm taskB xấu đi. Chỉ cộng losses theo weights không xử lý hướng gradient conflict.

## Vì sao phương pháp tiếp theo xuất hiện?

Uniform/weighted multi-task loss→PCGrad gradient surgery. Khi g_i·g_j<0, project g_i khỏi thành phần đối nghịch với g_j trước aggregation; randomized projection order giảm systematic bias.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Compute gradient từng task trên shared parameters, flatten vector hoặc structured equivalent. For shuffled other tasks, conditional projection with norm guard; aggregate adjusted gradients và update. Task-specific heads có parameters/masks riêng cần xử lý unused gradients. This is optimization method, not architecture head mới.

```math
g_i\leftarrow g_i-\frac{g_i^Tg_j}{\|g_j\|^2}g_j\quad\text{if }g_i^Tg_j<0
```

Local gradient geometry không bảo đảm global Pareto optimum; task scaling/curvature và stochasticity còn quan trọng. Extra backward per task tốn compute. Report each-task metrics and compute, not only average. Lab one projection exact, không complete randomized PCGrad optimizer.

<!-- OWN_FLOW_START -->
## Sơ đồ cơ chế để đối chiếu

![Sơ đồ giải thích tự vẽ: Multi-task gradient conflict và projection methods](../../docs/assets/flows-v2/nlpv2-076.svg)

*Sơ đồ giải thích tự vẽ từ cơ chế trong bài. Các nhánh train/inference cần đọc cùng phần mô tả và hình paper phía dưới.*
<!-- OWN_FLOW_END -->

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Multi-task gradient conflict và projection methods](../../docs/assets/papers-v2/nlpv2-076.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2001.06782#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình loss surfaces và gradient arrows; projection quyết định tại parameter point hiện tại, không sửa forward features trực tiếp.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab remove conflicting component và verify orthogonality with comparison gradient.

Chạy: `python examples/nlpv2/076-pcgrad.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
a=torch.tensor([1.,-2.,1.]);b=torch.tensor([-1.,1.,0.]);dot=a@b
assert dot<0
projected=a-dot/b.square().sum()*b
assert abs(float(projected@b))<1e-6
print('gradient before/after projection:',a.tolist(),projected.tolist())
```

## Câu hỏi và ablation cần tự trả lời

Same task weights/steps, compare baseline/PCGrad; log conflict frequency và cos ines. Seed order projection, task imbalance and disjoint/shared-parameter handling.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2001.06782)
- [PDF gốc](https://arxiv.org/pdf/2001.06782)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
