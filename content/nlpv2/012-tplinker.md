# Token-pair linking và handshaking representation

> NLPV2 · 012/100 · Structured information extraction

## Vấn đề nghiên cứu

Cascade extraction tránh một số overlap nhưng có exposure gap giữa subject GT lúc train và subject dự đoán lúc test. Cần biểu diễn entities và relations trực tiếp trên các cặp token.

## Vì sao phương pháp tiếp theo xuất hiện?

CasRel factorize subject rồi object; TPLinker dùng handshaking tagging trên upper-triangle token-pair matrix. Entity boundaries, subject/object heads và tails tạo links đủ để khôi phục triple trong một stage.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Mỗi cặp i≤j có representation từ h_i,h_j. EH-to-ET xác định entity span; SH-to-OH và ST-to-OT xác định liên kết relation cùng chiều/đảo chiều. Inference cần đồng thời entity spans, head links và tail links nhất quán; chỉ một head-link chưa chứng minh triple hợp lệ. Số pair O(L²) là cost thật dù flatten thành vector.

```math
K=L(L+1)/2,\quad z_{ij}=\tanh(W[h_i;h_j]+b),\quad \mathcal T=\operatorname{Join}(E,HH,TT)
```

Các loại tags/loss theo paper cần giữ hướng relation, không gom SH/OH vì bảng chỉ lưu tam giác trên. Long documents làm quadratic memory lớn; pair sampling có thể bỏ positives. Exact triple F1 theo overlap categories là kiểm tra cơ chế tốt hơn chỉ average. Lab chỉ tạo indexing, chưa decode full triple.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Token-pair linking và handshaking representation](../../docs/assets/papers-v2/nlpv2-012.webp)

*Hình gốc · Figure 3 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2010.13415#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình có các hàng EH/ET, SH/OH và ST/OT trên cùng handshaking sequence. Theo một triple cụ thể qua cả ba nhóm links để hiểu decoder join.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab handshaking upper triangle với torch.triu_indices và kiểm tra mọi span có đúng một index.

Chạy: `python examples/nlpv2/012-tplinker.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
l,d=7,16;h=torch.randn(l,d);i,j=torch.triu_indices(l,l)
pair=nn.Linear(2*d,24)(torch.cat([h[i],h[j]],-1))
assert len(i)==l*(l+1)//2
lookup={(int(a),int(b)):k for k,(a,b) in enumerate(zip(i,j))}
assert (2,5) in lookup and (5,2) not in lookup
print('handshaking sequence:',tuple(pair.shape),'span index',lookup[2,5])
```

## Câu hỏi và ablation cần tự trả lời

Đo memory theo L; cố ý xóa một tail-link để xem triple nào bị loại. So cascade với one-stage ở cùng encoder, báo oracle entity ceiling.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2010.13415)
- [PDF gốc](https://arxiv.org/pdf/2010.13415)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-relation](../../projects/nlp-relation/README.md) và chạy [notebook từng bước](../../projects/nlp-relation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
