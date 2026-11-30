# Multilingual transfer, language imbalance và sparse experts

> NLPV2 · 068/100 · Multilingual and discrete representation

## Vấn đề nghiên cứu

Multilingual MT có data imbalance cực lớn; high-resource languages chiếm training và low-resource directions thiếu mined parallel data/quality. Architecture thôi không giải được curation và evaluation.

## Vì sao phương pháp tiếp theo xuất hiện?

Multilingual dense MT→NLLB large-scale pipeline: data mining/filtering, low-resource techniques, sparse MoE capacity và human-centered evaluation. Không thu hẹp chủ đề thành “dùng một pretrained translation checkpoint”.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Language identification và multilingual mining tạo bitext; quality filters/backtranslation bổ sung low-resource data. Seq2seq multilingual model dùng language tags và dense/sparse expert variants; sampling/regularization cân bằng transfer với interference. FLORES evaluation nhiều directions và human checks, toxicity/cultural concerns thuộc data/output quality của nghiên cứu.

```math
p(\ell)\propto n_\ell^\alpha,\quad 0<\alpha<1,\qquad y\sim p(y|x,\ell_{src},\ell_{tgt})
```

Upsampling không tạo information mới và có thể overfit/noisy duplicated pairs. Model scale/data/license khác small bilingual baseline nên compare controlled. Report language/direction macro averages, resource buckets và adequacy, không để high-resource microaverage che failures. Lab temperature sampling only.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Multilingual transfer, language imbalance và sparse experts](../../docs/assets/papers-v2/nlpv2-068.webp)

*Hình gốc · Figure 1 · trang PDF 5. [Mở PDF nguồn](https://arxiv.org/pdf/2207.04672#page=5). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình toàn pipeline bắt đầu data chứ không chỉ network. Theo resource buckets và evaluation trước khi diễn giải multilingual scaling claims.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab sampling probabilities theo sizes và alpha, xem low-resource exposure tăng.

Chạy: `python examples/nlpv2/068-nllb.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
n=torch.tensor([1000000.,10000.,100.]);p=n/n.sum();balanced=n**.3;balanced=balanced/balanced.sum()
assert balanced[-1]>p[-1]
print('raw / temperature language probabilities:',p.tolist(),balanced.tolist())
```

## Câu hỏi và ablation cần tự trả lời

Ablate mining quality vs model capacity at fixed data; vary sampling exponent và log per-language overfitting. Evaluate both directions, scripts and domain shifts.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2207.04672)
- [PDF gốc](https://arxiv.org/pdf/2207.04672)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
