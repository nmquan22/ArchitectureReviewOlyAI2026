# Semantic role labeling và predicate–argument structure

> NLPV2 · 007/100 · Syntax, semantics and discourse

## Vấn đề nghiên cứu

Semantic role labeling xác định ai làm gì với ai, khi nào/ở đâu, có điều kiện theo predicate. Một token có thể là argument của nhiều predicates với roles khác nhau.

## Vì sao phương pháp tiếp theo xuất hiện?

Independent sequence tagging → predicate-conditioned labels → syntax-aware message passing để đưa dependency neighborhood vào representation → kiểm tra dependency parser errors thay gold syntax.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Syntax GCN truyền messages trên dependency arcs có hướng/label, kết hợp self loops và gates. Predicate indicator/context giúp cùng span nhận role khác theo predicate đang hỏi. Syntax có thể cung cấp đường tắt giữa predicate và argument xa trên sequence, nhưng parser sai sẽ tạo cạnh truyền thông tin nhiễu.

```math
h_i^\prime=\operatorname{ReLU}(\sum_{j\in N(i)}\eta_{ij}[W_{dir(j,i)}h_j+b_{label(j,i)}])
```

Topic này dựa paper syntax GCN cho SRL; không coi mọi SRL model đều cần graph. Đánh giá span-based và dependency-based SRL dùng units khác nhau; role F1 trên gold predicates khác joint predicate detection.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Semantic role labeling và predicate–argument structure](../../docs/assets/papers-v2/nlpv2-007.webp)

*Hình gốc · Figure 1 · trang PDF 1. [Mở PDF nguồn](https://arxiv.org/pdf/1703.04826#page=1). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Nhìn dependency edges nào giúp nối predicate với distant argument. Chú ý edge gates làm model có thể giảm tin vào một cạnh, không bảo đảm sửa được cây sai.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Cô lập relation-direction transforms cùng message gate trên graph nhỏ.

Chạy: `python examples/nlpv2/007-semantic-role.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
h=torch.randn(4,12); src=torch.tensor([0,1,2]);dst=torch.tensor([1,2,3])
W=nn.Parameter(torch.randn(2,12,12)*.1);direction=torch.tensor([0,1,0])
messages=torch.einsum('ed,edh->eh',h[src],W[direction])
gate=nn.Linear(24,1)(torch.cat([h[src],h[dst]],-1)).sigmoid()
agg=torch.zeros_like(h).index_add(0,dst,messages*gate)
out=F.relu(h+agg);out.sum().backward();print(out.shape)
```

## Câu hỏi và ablation cần tự trả lời

So gold syntax và predicted syntax, báo gap riêng. Khi pre-trained contextual encoder rất mạnh, syntax branch còn thêm signal hay chỉ thêm parameters?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1703.04826)
- [PDF gốc](https://arxiv.org/pdf/1703.04826)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-parsing](../../projects/nlp-parsing/README.md) và chạy [notebook từng bước](../../projects/nlp-parsing/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
