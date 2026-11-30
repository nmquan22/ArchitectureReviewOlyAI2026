# Code representation với data-flow edges

> NLPV2 · 049/100 · Programs, tables and numerical reasoning

## Vấn đề nghiên cứu

Code token order không biểu diễn đầy đủ value dependencies. Hai biến gần text có thể không liên quan, trong khi value flow nối các vị trí xa nhau.

## Vì sao phương pháp tiếp theo xuất hiện?

CodeBERT token-only→GraphCodeBERT đưa data-flow nodes/edges vào pretraining và graph-guided attention. Data flow là “where-the-value-comes-from”, nhẹ hơn full AST nhưng cần parser/extractor.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Input gồm code tokens, optional natural-language text và data-flow variable nodes. Attention mask nối graph nodes tới source-code positions và neighbors data flow; text/code có connectivity theo recipe. Pretraining masked language modeling, data-flow edge prediction và variable-token alignment. Node embeddings thường initialized từ related code token embeddings.

```math
\alpha_{ij}=\operatorname{softmax}_j(q_i^Tk_j/\sqrt d+M_{ij}),\quad M_{ij}=-\infty\ \text{if graph forbids}
```

Parser failure/unsupported language khiến graph thiếu/sai; dynamic language data flow khó approximate. Graph mask không thực thi program nên không bảo đảm semantic equivalence. Report retrieval/clone/translation metrics và project-disjoint robustness; syntax-preserving renames/control-flow changes là stress tests.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Code representation với data-flow edges](../../docs/assets/papers-v2/nlpv2-049.webp)

*Hình gốc · Figure 2 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2009.08366#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình code tokens và data-flow nodes bên dưới transformer; dotted connections là graph-guided allowed interactions, khác positional adjacency.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab graph-guided mask nối data-flow nodes và code positions; kiểm tra blocked attention weights0.

Chạy: `python examples/nlpv2/049-graphcodebert.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
n,d=7,16;x=torch.randn(1,n,d);allowed=torch.eye(n,dtype=torch.bool);allowed[:4,:4]=True
for a,b in [(4,1),(5,2),(6,3),(4,5),(5,6)]:allowed[a,b]=allowed[b,a]=True
att=nn.MultiheadAttention(d,4,batch_first=True);y,w=att(x,x,x,attn_mask=~allowed)
assert w[0][~allowed].abs().max()<1e-7
print('graph attention allowed edges:',int(allowed.sum()))
```

## Câu hỏi và ablation cần tự trả lời

Remove graph edges vs random edges vs correct graph same mask density. Rename vars, reorder independent statements; measure extractor coverage và errors để không gán mọi failure cho encoder.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2009.08366)
- [PDF gốc](https://arxiv.org/pdf/2009.08366)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
