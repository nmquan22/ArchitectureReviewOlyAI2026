# Incremental constrained decoding bằng parser state

> NLPV2 · 042/100 · Programs, tables and numerical reasoning

## Vấn đề nghiên cứu

LM sinh SQL có thể tạo cú pháp invalid hoặc identifiers không thuộc schema. Parse sau khi sinh chỉ phát hiện lỗi khi quá muộn; beam tốt có thể đã bị prune.

## Vì sao phương pháp tiếp theo xuất hiện?

Post-hoc validation→PICARD incremental parsing trong decoding: candidate next tokens được kiểm tra trước khi vào beam, giữ các prefixes có thể hoàn thành thành program hợp lệ. Parser là constraint engine ngoài LM, không train một head “valid/invalid”.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Subword candidates được detokenize incremental và parser state thử tiếp tục. Modes kiểm tra lexing, parsing hoặc guarded schema constraints tùy setup. Prefix chưa hoàn chỉnh vẫn có thể hợp lệ; token kết thúc chỉ legal khi parse hoàn tất. Tokenization có thể kết thúc giữa keyword/string nên parse API phải chấp nhận partial input.

```math
P_{legal}(v|h)\propto P_{LM}(v|h)\,\mathbf1[\operatorname{ParserAcceptsPrefix}(h\oplus v)]
```

Valid syntax không bảo đảm đúng query semantics hoặc safe execution. Parser checks tăng latency và top-k candidate cap có thể không còn legal option; need fallback explicit. Execution/test-suite accuracy cùng invalid-rate và latency là metrics. Lab simplified finite-state SQL grammar, không PICARD parser đầy đủ.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Incremental constrained decoding bằng parser state](../../docs/assets/papers-v2/nlpv2-042.webp)

*Hình gốc · Figure 2 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2109.05093#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình search tree có branches bị parser loại tại expansion. Green prefix không nhất thiết đã là SQL hoàn chỉnh, chỉ có thể tiếp tục hợp lệ.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab logit masking theo parser-state legal vocabulary, minh họa constraint trước sampling.

Chạy: `python examples/nlpv2/042-picard.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
vocab=['SELECT','FROM','name','users','<eos>'];state='after_select';legal={'after_select':{'name'},'after_column':{'FROM'}}
logits=torch.tensor([3.,2.,1.,4.,0.]);mask=torch.tensor([w in legal[state] for w in vocab]);masked=logits.masked_fill(~mask,-torch.inf)
assert vocab[int(masked.argmax())]=='name'
print('legal next-token distribution:',masked.softmax(0).tolist())
```

## Câu hỏi và ablation cần tự trả lời

Lex-only vs parse vs schema guards; measure execution accuracy, invalid-rate và beam expansion cost. Test subwords inside quotes, ambiguous incomplete prefixes và constraints hết legal token.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2109.05093)
- [PDF gốc](https://arxiv.org/pdf/2109.05093)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
