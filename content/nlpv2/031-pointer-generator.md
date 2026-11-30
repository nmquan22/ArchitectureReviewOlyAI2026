# Abstractive summarization với pointer–generator mixture

> NLPV2 · 031/100 · Generation and transduction

## Vấn đề nghiên cứu

Abstractive summarization phải vừa viết lại vừa giữ tên riêng/số liệu. Fixed-vocabulary decoder có thể UNK hoặc thay tên, attention thuần chỉ tạo context chứ chưa copy token vào output distribution.

## Vì sao phương pháp tiếp theo xuất hiện?

Seq2seq attention → pointer-generator trộn generate và copy, thêm coverage giảm lặp. Copy không thay toàn bộ decoder: cùng một output word có thể nhận mass từ vocabulary branch và nhiều vị trí source chứa từ đó.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Attention a_t trên source tạo context, vocabulary softmax từ decoder/context. Gate p_gen tính từ context, state và input token. Attention mass scatter-add theo source token IDs vào extended vocabulary, kể cả OOV của riêng example. Coverage sum previous attentions thêm input attention và penalty overlap.

```math
P(w)=p_{gen}P_{vocab}(w)+(1-p_{gen})\sum_{i:x_i=w}a_{ti},\quad L_{cov}=\sum_i\min(a_{ti},\sum_{t^\prime<t}a_{t^\prime i})
```

Copy tên đúng không bảo đảm fact đúng: entity có thể được gán relation sai. Extended vocab cần per-example mapping và batch padding; tokenization khác làm copy IDs sai. ROUGE thưởng overlap, cần evaluate repetition/factuality riêng. Lab mass conservation của mixed distribution.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Abstractive summarization với pointer–generator mixture](../../docs/assets/papers-v2/nlpv2-031.webp)

*Hình gốc · Figure 3 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1704.04368#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình pointer-generator có hai distributions đi vào gate, merge trên extended vocabulary. Theo cùng word xuất hiện nhiều lần trong source để hiểu scatter-add.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab scatter-add repeated source words và OOV ID; kiểm tra probability sums1.

Chạy: `python examples/nlpv2/031-pointer-generator.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
pv=torch.tensor([.2,.3,.5,0.,0.]);ids=torch.tensor([1,4,1]);att=torch.tensor([.2,.5,.3]);pc=torch.zeros(5).scatter_add_(0,ids,att)
p=.4*pv+.6*pc
assert torch.allclose(p.sum(),torch.tensor(1.)) and torch.allclose(pc[1],torch.tensor(.5))
print('extended vocab distribution:',p.tolist())
```

## Câu hỏi và ablation cần tự trả lời

Copy-only vs generate-only vs mixture; báo rare-name exact match và hallucination relations. Coverage có làm model bỏ qua repeated legitimate mentions không?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1704.04368)
- [PDF gốc](https://arxiv.org/pdf/1704.04368)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
