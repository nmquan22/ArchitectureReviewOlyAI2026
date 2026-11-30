# Lexically constrained generation và grid beam search

> NLPV2 · 040/100 · Generation and transduction

## Vấn đề nghiên cứu

Một số applications yêu cầu target chứa exact terminology. Boost logits vài tokens không bảo đảm phrase nhiều tokens xuất hiện đúng, beam search thường có thể bỏ constraint.

## Vì sao phương pháp tiếp theo xuất hiện?

Unconstrained beam → Grid Beam Search chia beams theo số constraint tokens đã thỏa; active constraints được tiếp tục đến khi hoàn thành, search có chiều coverage bên cạnh thời gian. Đây là hard lexical constraints, khác prompt yêu cầu lịch sự.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Hypothesis state gồm generated prefix, constraint coverage và active phrase progress. Tại mỗi step, expand ordinary tokens/start constraint/continue active constraint trong legal transitions. Beams theo coverage tránh pruning hết hypotheses đang hoàn thành phrase có xác suất thấp. EOS chỉ chấp nhận khi required constraints đã đủ; budget có thể làm infeasible.

```math
B_{t,c}=\operatorname{TopK}\{h:\operatorname{len}(h)=t,\operatorname{covered}(h)=c\}
```

Constraint satisfaction không bảo đảm grammatical/semantic fit; conflicting constraints cần policy. Phrase subword tokenization và overlap phải đúng automaton, không count raw substrings tùy ý. Report constraint success cùng BLEU/quality và decoding cost. Lab state-machine coverage, không full beam scorer.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Lexically constrained generation và grid beam search](../../docs/assets/papers-v2/nlpv2-040.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/1704.07138#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình grid: ngang là time, dọc là constraint coverage. Theo màu beams khi bắt đầu/tiếp tục/kết thúc một phrase; không phải beam search top-k paths thông thường.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab theo dõi exact token phrase bằng state automaton cho một constraint; demonstrates multi-token progress.

Chạy: `python examples/nlpv2/040-constrained-beam.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
phrase=[7,8,9];stream=[1,7,8,3,7,8,9,2];state=0;ok=False
for tok in stream:
 if tok==phrase[state]:state+=1
 else:state=1 if tok==phrase[0] else 0
 if state==len(phrase):ok=True;break
assert ok
print('lexical constraint completed:',phrase)
```

## Câu hỏi và ablation cần tự trả lời

Constraint length/count tăng thì latency và quality ra sao? Test overlapping phrases và repeated constraint; phân biệt token exactness với detokenized text exactness.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1704.07138)
- [PDF gốc](https://arxiv.org/pdf/1704.07138)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
