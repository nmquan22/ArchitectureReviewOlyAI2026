# Program synthesis qua learned search guidance

> NLPV2 · 047/100 · Programs, tables and numerical reasoning

## Vấn đề nghiên cứu

Program synthesis từ input/output examples có search space tăng exponential theo program length. Neural model sinh trực tiếp program dễ invalid hoặc chỉ khớp một example.

## Vì sao phương pháp tiếp theo xuất hiện?

Enumerative search→DeepCoder học dự đoán functions nào có trong program, rồi dùng probabilities để ưu tiên symbolic search trong DSL. Neural prediction hướng search, evaluator xác minh candidate trên examples; không thay execution bằng confidence.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Encoder fixed-format input/output examples, pool across examples, multi-label head predict presence of DSL functions. Search sắp thứ tự functions/prune phù hợp strategies paper, enumerate typed programs và execute all examples. Synthetic programs sinh training pairs, input/output bounds và DSL quyết định domain. General-purpose code không nằm trong scope gốc.

```math
p(f\in P|\{(x_i,y_i)\})=\sigma(g_f(E(examples))),\quad \hat P=\operatorname{Search}(p,\operatorname{ExecuteChecks})
```

Program khớp finite examples có thể sai unseen inputs; cần additional tests/semantic uniqueness. Search speedup đo time-to-solution với timeout và length distributions, không classification accuracy alone. Synthetic generator distribution có thể bias functions/correlations. Lab guided enumeration tiny DSL.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Program synthesis qua learned search guidance](../../docs/assets/papers-v2/nlpv2-047.webp)

*Hình gốc · Figure 2 · trang PDF 5. [Mở PDF nguồn](https://arxiv.org/pdf/1611.01989#page=5). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình neural network dự đoán function probabilities từ IO examples. Output không phải executable program ngay; search+execution mới tạo verified candidate.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab rank candidate operators rồi execute trên nhiều examples, giữ validation tách khỏi heuristic.

Chạy: `python examples/nlpv2/047-deepcoder.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
ops={'sum':lambda x:sum(x),'max':lambda x:max(x),'len':lambda x:len(x)}
rank=['max','sum','len'];examples=[([1,2,3],6),([4,-1],3)];tried=[]
for name in rank:
 tried.append(name)
 if all(ops[name](x)==y for x,y in examples):found=name;break
assert found=='sum'
print('verified program / candidates tried:',found,tried)
```

## Câu hỏi và ablation cần tự trả lời

Uniform vs learned search ordering same timeout; evaluate longer programs/unseen function compositions. Thêm hidden IO tests để đo spurious solutions và semantic generalization.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1611.01989)
- [PDF gốc](https://arxiv.org/pdf/1611.01989)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
