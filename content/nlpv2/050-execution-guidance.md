# Program decoding với partial execution constraints

> NLPV2 · 050/100 · Programs, tables and numerical reasoning

## Vấn đề nghiên cứu

Syntactically valid SQL/program vẫn có thể type-error, invalid columns hoặc empty intermediate results đáng ngờ. Beam search dùng token probabilities không tận dụng executable semantics.

## Vì sao phương pháp tiếp theo xuất hiện?

Grammar constraints→execution-guided decoding: execute partial programs khi đủ semantic unit, prune candidates lỗi hoặc vi phạm constraints theo task. Execution là feedback trong search, không chỉ chấm final programs.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Decoder beam tạo partial SQL; ở checkpoints như completed WHERE condition, chạy query/partial executor trên DB hoặc abstract domain. Lỗi type/runtime loại branch. Empty-result pruning là heuristic có thể sai nếu correct answer thật empty; cần phân biệt hard invalid và soft suspicion. Sandboxed read-only execution/timeouts trong thực tế là engineering prerequisite.

```math
B_{t+1}=\operatorname{TopK}\{h\oplus a:\operatorname{ValidExecute}(\operatorname{Partial}(h\oplus a))\}
```

Execution result trên một DB không bảo đảm query semantics, spurious queries có cùng answer. Latency tăng và execution-guidance có thể không áp dụng cho incomplete syntax. Report execution/test-suite accuracy, invalid-rate, timeout/pruned-correct counts. Lab tiny arithmetic partial validation thay DB thật.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Program decoding với partial execution constraints](../../docs/assets/papers-v2/nlpv2-050.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1807.03100#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Paper decoder/SQL example đi kèm phần partial execution. Theo thời điểm query đủ để execute; không đòi chạy every single subword prefix.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab distinguish execution error từ legitimate zero/empty-like value, tránh prune mọi falsey result.

Chạy: `python examples/nlpv2/050-execution-guidance.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
def execute_div(a,b):
 if b==0:return {'valid':False,'error':'division by zero'}
 return {'valid':True,'value':a/b}
beam=[(2,0),(0,3),(6,2)];kept=[(a,b) for a,b in beam if execute_div(a,b)['valid']]
assert (0,3) in kept and (2,0) not in kept
print('execution-valid candidates:',kept)
```

## Câu hỏi và ablation cần tự trả lời

Compare grammar-only vs execution guidance same beam; measure false pruning của empty answers. Add adversarial DB instances/test suites để phân biệt spurious execution matches.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1807.03100)
- [PDF gốc](https://arxiv.org/pdf/1807.03100)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
