# Word-sense disambiguation qua context–gloss matching

> NLPV2 · 092/100 · Language science and grounded evaluation

## Vấn đề nghiên cứu

Word-sense disambiguation chọn nghĩa cho một occurrence trong context, không gán một nghĩa cố định cho mọi lần xuất hiện của word. Sense inventory có gloss definitions hữu ích khi labels ít.

## Vì sao phương pháp tiếp theo xuất hiện?

GlossBERT chuyển bài toán thành matching giữa sentence context và từng candidate gloss. Sense description được đưa vào input thay vì chỉ dùng sense ID trong fixed output head; vẫn bị giới hạn bởi candidate inventory.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Đánh dấu đúng target occurrence, tạo sentence–gloss pair theo construction variant rồi dùng shared BERT scorer. Rank hoặc normalize scores trong candidate senses của word. Training tạo positive/negative pairs từ gold senses. Wordpiece alignment, part-of-speech và multiword targets cần preprocessing rõ ràng; không highlight mọi occurrence cùng surface form.

```math
\hat s=\arg\max_{s\in S(w)}g_\theta([context;gloss(s)])
```

Candidate recall là trần của accuracy. Glosses gần nghĩa khiến phân biệt khó, và context có cùng word nhiều lần dễ làm marker sai. Báo all-words F1, rare/unseen senses và giữ cùng inventory giữa methods. Gloss-only control có thể phát hiện shortcut về label frequency.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Bảng gốc: Word-sense disambiguation qua context–gloss matching](../../docs/assets/papers-v2/nlpv2-092.webp)

*Bảng gốc · Table 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/1908.07245#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Paper không có hình architecture; bảng construction methods cho thấy cách dựng sentence/gloss pair. Equation và mini-lab giải thích scoring.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab shared pair scorer và normalize theo từng word có candidate count khác nhau; không tải BERT checkpoint.

Chạy: `python examples/nlpv2/092-glossbert.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
pairs=torch.randn(5,32);head=nn.Linear(32,1);scores=head(pairs).squeeze(-1);groups=[slice(0,2),slice(2,5)]
probs=[scores[g].softmax(0) for g in groups]
assert all(torch.allclose(p.sum(),torch.tensor(1.)) for p in probs)
print('sense candidate probabilities:',[p.tolist() for p in probs])
```

## Câu hỏi và ablation cần tự trả lời

Context-only, gloss-only và paired controls; ablate target markers, negative sampling. Test rare senses, MWEs và word lặp với hai nghĩa trong cùng câu.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1908.07245)
- [PDF gốc](https://arxiv.org/pdf/1908.07245)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-candidates](../../projects/nlp-candidates/README.md) và chạy [notebook từng bước](../../projects/nlp-candidates/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
