# Numerical reasoning qua number graph và comparison operations

> NLPV2 · 045/100 · Programs, tables and numerical reasoning

## Vấn đề nghiên cứu

Reading comprehension có số cần comparison, counting, arithmetic; embeddings của “12” và “7” không tự bảo đảm learned ordering. Span head đơn thuần không thể trả answer ngoài text.

## Vì sao phương pháp tiếp theo xuất hiện?

Extractive QA→NumNet numerically-aware graph trên numbers trong question/passage. Edges encode comparison ordering, message passing bổ sung relative numeric relationships rồi answer heads xử lý span/count/arithmetic theo setup.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Contextual encoder lấy representations tại number tokens; number graph phân biệt question/passage nodes và greater/less relations. GNN gated messages cập nhật number features, đưa ngược về passage representations. Answer module chọn answer type và arguments/operations. Parsing signed/decimal/word numbers là preprocessing quan trọng trước graph.

```math
h_i^{l+1}=\operatorname{Update}(h_i^l,\sum_{j:n_j>n_i}\alpha_jW_>h_j^l+\sum_{j:n_j\le n_i}\alpha_jW_\le h_j^l)
```

Value leakage không phải lỗi nếu task cho text numbers, nhưng sử dụng answer để chọn relevant numbers thì là leakage. Numerical graph không tự hỗ trợ mọi multiplication/unit conversion; label heads giới hạn operations. Evaluate EM/F1 theo question types và perturb numeric values giữ text template.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Numerical reasoning qua number graph và comparison operations](../../docs/assets/papers-v2/nlpv2-045.webp)

*Hình gốc · Figure 1 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1910.06701#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình number graph nằm giữa contextual encoding và answer module. Cạnh biểu diễn numerical relation thật, không chỉ token co-occurrence graph.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab comparison graph có exact numeric edges và learned value features, verify changing numbers changes topology.

Chạy: `python examples/nlpv2/045-numnet.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
nums=torch.tensor([12.,7.,20.,-2.]);greater=nums[:,None]>nums[None,:];h=torch.randn(4,16)
msg=greater.float()@nn.Linear(16,16)(h);out=nn.GRUCell(16,16)(msg,h)
assert not greater.diag().any() and greater[2,0]
print('numeric ordering graph:',greater.int().tolist(),'features',tuple(out.shape))
```

## Câu hỏi và ablation cần tự trả lời

Remove value-comparison edges, keep parameter budget; test number swaps and out-of-range values. Báo errors do parsing numbers, reasoning và answer-type choice riêng.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1910.06701)
- [PDF gốc](https://arxiv.org/pdf/1910.06701)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-candidates](../../projects/nlp-candidates/README.md) và chạy [notebook từng bước](../../projects/nlp-candidates/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
