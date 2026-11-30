# Data selection qua importance resampling trong feature space

> NLPV2 · 075/100 · Learning, adaptation and optimization

## Vấn đề nghiên cứu

Pretraining raw corpus rất lớn nhưng target-domain distribution có thể khác. Encode toàn corpus bằng lớn LM để chọn data quá đắt; cần selection features rẻ có statistical justification.

## Vì sao phương pháp tiếp theo xuất hiện?

Heuristic filtering/nearest embeddings→DSIR density-ratio importance resampling trong hashed ngram feature space. Estimate target vs raw feature distributions và sample documents theo weights để selected corpus gần target.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Token/ngram counts hash thành features; fit distribution models cho raw và target, compute log importance ratio, normalize/clip theo practical setup và resample without replacement theo algorithm. Target samples phải thực sự đại diện domain, không là hidden test labels. Selection không train LM mỗi candidate document.

```math
w(x)\propto p_{target}(\phi(x))/p_{raw}(\phi(x)),\quad \log w=\sum_jc_j(x)\log(q_j/p_j)
```

Hashed features lose semantics và collisions, ratio extremes có thể chọn boilerplate/duplicates. Selected-data quality phải đo downstream same training token budget, không distribution fit alone. Low-resource target estimate noisy cần smoothing. Lab multinomial feature ratio simplified, not exact fullDSIR pipeline.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Data selection qua importance resampling trong feature space](../../docs/assets/papers-v2/nlpv2-075.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2302.03169#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình target/raw distributions→importance estimator→selected subset. Features để fit distribution không phải labels tốt/xấu có sẵn cho mọi document.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab log-density-ratio weights và stable normalization bằng softmax.

Chạy: `python examples/nlpv2/075-dsir.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
p=torch.tensor([.7,.2,.1]);q=torch.tensor([.2,.3,.5]);counts=torch.tensor([[8.,1.,1.],[1.,3.,6.],[3.,4.,3.]])
logw=counts@(q.log()-p.log());weights=logw.softmax(0)
assert int(weights.argmax())==1
print('importance-resampling weights:',weights.tolist())
```

## Câu hỏi và ablation cần tự trả lời

Compare random/heuristic/DSIR at equal selected tokens; inspect duplicates/extreme weights. Hold target eval docs out, vary target sample size and hashing dimensionality.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2302.03169)
- [PDF gốc](https://arxiv.org/pdf/2302.03169)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
