# Dependency parsing: biaffine arc scoring và global tree constraints

> NLPV2 · 001/100 · Syntax, semantics and discourse

## Vấn đề nghiên cứu

Dependency parsing dự đoán một directed tree trên tokens, không phải independent token tags. Mỗi token thường có một head, một root và không có cycle; các điều kiện này làm decoding thành phần cốt lõi.

## Vì sao phương pháp tiếp theo xuất hiện?

Pairwise MLP arc scores → tách dependent/head projections → biaffine scoring để mô hình hóa tương tác có hướng → tree decoder xử lý conflicts mà argmax từng token không sửa được.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Encoder tạo H[L,D], hai MLP sinh dependent/head vectors. Biaffine score có bilinear interaction và affine bias; label head có thể dùng projections khác. Training có thể CE theo head của từng dependent, nhưng inference cần nonprojective MST hoặc projective Eisner theo protocol. UAS bỏ relation label, LAS yêu cầu cả arc và label đúng.

```math
s(i\leftarrow j)=h_i^{dep\,T}Uh_j^{head}+w^T[h_i^{dep};h_j^{head}]+b,\quad T^*=\arg\max_T\sum_{(j\to i)\in T}s(i\leftarrow j)
```

Chiều score matrix phải cố định: row là dependent hay head. Self-arcs phải bị mask. Independent head choices có thể tạo cycle dù từng row có softmax hợp lệ; root convention còn quyết định single-root vs multi-root decoding.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Dependency parsing: biaffine arc scoring và global tree constraints](../../docs/assets/papers-v2/nlpv2-001.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1611.01734#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Phân biệt arc scoring và label scoring; đọc figure hoặc method excerpt cùng phần decoding để thấy biaffine không tự đảm bảo tree. Đừng nhầm root token với PAD.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab dựng một score matrix mà local argmax tạo cycle. Điều này chứng minh vì sao output validity không thể được suy từ loss token-level.

Chạy: `python examples/nlpv2/001-biaffine.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
s=torch.tensor([[-1e9,5.,1.],[5.,-1e9,1.],[2.,1.,-1e9]])
heads=s.argmax(-1)
assert heads[0]==1 and heads[1]==0
h=torch.randn(3,8); U=nn.Parameter(torch.randn(8,8)*.1)
biaffine=h@U@h.T
loss=F.cross_entropy(biaffine,torch.tensor([1,2,0]));loss.backward()
print('local cycle 0↔1',heads.tolist(),'biaffine shape',biaffine.shape)
```

## Câu hỏi và ablation cần tự trả lời

Implement MST/Eisner riêng và so valid-tree rate với local argmax. Nếu gold trees không projective, một projective decoder đặt upper bound gì lên LAS?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1611.01734)
- [PDF gốc](https://arxiv.org/pdf/1611.01734)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-parsing](../../projects/nlp-parsing/README.md) và chạy [notebook từng bước](../../projects/nlp-parsing/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
