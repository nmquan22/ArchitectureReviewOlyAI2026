# Grammar-based semantic parsing và transition systems

> NLPV2 · 043/100 · Programs, tables and numerical reasoning

## Vấn đề nghiên cứu

Programs/logical forms có syntax tree, typed fields và constraints; token seq2seq lãng phí probability mass vào invalid structures và không biết frontier cần loại node nào.

## Vì sao phương pháp tiếp theo xuất hiện?

Surface code generation→TranX transition system theo ASDL grammar. Decoder chọn ApplyRule, Reduce và GenToken actions để xây AST; grammar ràng buộc legal actions theo frontier field. Generalization sang ngôn ngữ mới qua grammar schema thay vì viết decoder khác.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

State giữ partial AST, frontier node/field và parent action. ApplyRule mở composite node; GenToken điền primitive value có copy mechanism; Reduce đóng optional/multiple fields khi hợp lệ. Neural decoder dùng parent feeding và attention source để score actions. Render AST về source code sau khi complete; syntactic validity đến từ transition system.

```math
p(AST|x)=\prod_tp(a_t|a_{<t},x,\operatorname{frontier}_t),\quad a_t\in\mathcal A_{legal}(frontier_t)
```

Grammar-valid không có nghĩa type/execution correct; primitive identifiers và constants vẫn khó. Grammar/actions cần phù hợp target language version. Evaluate exact AST/code và execution trên multiple inputs; beam search failure khác model scoring error. Lab typed grammar expansion tiny arithmetic.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Grammar-based semantic parsing và transition systems](../../docs/assets/papers-v2/nlpv2-043.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/1810.02720#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình từ ASDL grammar qua transition actions tới AST. Nhìn frontier field quyết định legal next actions, khác output vocabulary fixed token-only.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab recursive AST construction với grammar, renderer không sinh arbitrary invalid strings.

Chạy: `python examples/nlpv2/043-tranx.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
from dataclasses import dataclass
@dataclass
class Num: value:int
@dataclass
class Add: left:object;right:object
def render(t):
 if isinstance(t,Num):return str(t.value)
 if isinstance(t,Add):return '('+render(t.left)+'+'+render(t.right)+')'
 raise TypeError(t)
tree=Add(Num(2),Add(Num(3),Num(4)));assert render(tree)=='(2+(3+4))'
print('grammar-built AST:',render(tree))
```

## Câu hỏi và ablation cần tự trả lời

Token decoder vs AST decoder same encoder; report syntax/type/execution errors riêng. Thử target grammar mới và identifiers unseen, kiểm tra copy path.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1810.02720)
- [PDF gốc](https://arxiv.org/pdf/1810.02720)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
