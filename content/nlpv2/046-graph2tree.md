# Math word problems: quantity graphs và expression-tree decoding

> NLPV2 · 046/100 · Programs, tables and numerical reasoning

## Vấn đề nghiên cứu

Math word problems cần ánh xạ quantities, units và quan hệ thành expression tree; sequence decoder dễ sinh sai precedence hoặc bỏ quantity relationships.

## Vì sao phương pháp tiếp theo xuất hiện?

Seq2seq equations→tree decoders→Graph2Tree quantities-aware graph encoder và tree-structured decoder. Graph đưa comparison/cell relationships vào number representations, decoder sinh operators/operands theo tree frontier.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Encode problem tokens, build quantity comparison graph và quantity-cell graph theo spans/units/context. GNN contextualize numeric nodes, tree decoder dự đoán operator hoặc number pointer, duy trì subtree states để composition. Expression execution tạo answer; answer-equal có thể do spurious wrong equation.

```math
h^*=\operatorname{GNN}(H,G_{quantity}),\quad p(T|P)=\prod_{n\in\operatorname{preorder}(T)}p(a_n|state_n,h^*)
```

Same answer từ different expressions có thể đúng hoặc spurious tùy units; compare expression equivalence và execution qua perturbations. Dataset template overlap gây memorization, split theo templates hard hơn random. Numeric normalization và constant vocabulary tạo representation ceiling. Lab tree execution safe customnodes không eval usertext.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Math word problems: quantity graphs và expression-tree decoding](../../docs/assets/papers-v2/nlpv2-046.webp)

*Hình gốc · Figure 1 · trang PDF 3. [Mở PDF nguồn](https://aclanthology.org/2020.acl-main.362.pdf#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình graph encoder→tree decoder, theo quantities đi vào graph và expression operands chọn từ number candidates. Tree generation không phải linear infix string không constraints.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab typed arithmetic tree và precedence, guard division by zero; full Graph2Tree encoder không triển khai.

Chạy: `python examples/nlpv2/046-graph2tree.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
def execute(t):
 if isinstance(t,(int,float)):return float(t)
 op,a,b=t;a,b=execute(a),execute(b)
 if op=='+':return a+b
 if op=='*':return a*b
 if op=='/':
  if b==0:raise ZeroDivisionError()
  return a/b
 raise ValueError(op)
tree=('*',('+',3,5),2);assert execute(tree)==16
print('tree execution:',execute(tree))
```

## Câu hỏi và ablation cần tự trả lời

Template-disjoint evaluation; swap quantities/units và kiểm tra expression thay hợp lý. So graph encoder vs text-only cùng tree decoder để tách gains.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://aclanthology.org/2020.acl-main.362.pdf)
- [PDF gốc](https://aclanthology.org/2020.acl-main.362.pdf)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-candidates](../../projects/nlp-candidates/README.md) và chạy [notebook từng bước](../../projects/nlp-candidates/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
