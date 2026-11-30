# Morphological inflection với character transduction và feature bundles

> NLPV2 · 065/100 · Multilingual and discrete representation

## Vấn đề nghiên cứu

Morphological inflection sinh dạng từ từ lemma và feature bundle, thường ít data nhưng transformations có regularities. Classifier fixed word vocab không sinh được unseen inflections.

## Vì sao phương pháp tiếp theo xuất hiện?

Rule/finite-state transduction→character seq2seq conditioned on morphosyntactic attributes. BIU-MIT2016 systems nghiên cứu feature embeddings, template-inspired decoding và bidirectional character encoders; đây là transduction có cấu trúc, không sentence translation thu nhỏ đơn giản.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Encode lemma characters và embeddings từng grammatical attribute, decoder attention sinh inflected form. Feature bundles unordered theo semantics nhưng serialization phải canonical để tránh spurious order effect. Template-style outputs có thể copy/transform lemma positions. Exact-match word accuracy nhạy một ký tự, char-level edit distance bổ sung failure analysis.

```math
p(form|lemma,F)=\prod_tp(c_t|c_{<t},E(lemma),\{e_f:f\in F\})
```

Split random forms có thể share lemma/paradigm; lemma-disjoint kiểm tra productive generalization khó hơn. Syncretism và irregular forms tạo multiple/ambiguous targets. Do not use future paradigm forms if task forbids. Lab attribute bundle pooling permutation-invariant là design exercise, không claim paper luôn dùng sum.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Morphological inflection với character transduction và feature bundles](../../docs/assets/papers-v2/nlpv2-065.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://aclanthology.org/W16-2007.pdf#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình morphological seq2seq ở dưới caption trên cùng cột: xem lemma, feature attributes và decoder chars. Figure crop đã chọn phần network, không vùng trắng trước caption.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab feature bundle embedding cộng vào character states, so permutation of feature order.

Chạy: `python examples/nlpv2/065-morphology.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
char=nn.Embedding(40,16);attr=nn.Embedding(12,16);lemma=torch.tensor([[3,7,9,2]]);features=torch.tensor([1,5,8])
f=attr(features).sum(0);g=attr(features.flip(0)).sum(0)
x=char(lemma)+f
assert torch.allclose(f,g,atol=1e-6) and x.shape==(1,4,16)
print('feature-conditioned lemma:',tuple(x.shape))
```

## Câu hỏi và ablation cần tự trả lời

Random vs lemma-disjoint splits; evaluate unseen feature combinations. Compare direct chars và edit/template outputs, report irregular vs regular forms.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://aclanthology.org/W16-2007.pdf)
- [PDF gốc](https://aclanthology.org/W16-2007.pdf)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
