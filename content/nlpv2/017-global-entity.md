# Collective entity disambiguation và global coherence

> NLPV2 · 017/100 · Structured information extraction

## Vấn đề nghiên cứu

Một tài liệu có nhiều mentions, mỗi mention mơ hồ nhưng các entities thường tạo chủ đề nhất quán. Chọn entity độc lập bỏ phí coherence toàn tài liệu.

## Vì sao phương pháp tiếp theo xuất hiện?

Local attention tập trung từ context liên quan tới candidate. Ganea–Hofmann kết hợp local neural scores với global pairwise entity compatibility và differentiable loopy belief propagation để jointly disambiguate mentions.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Candidate entity embeddings và word embeddings tạo local context attention. Graph có một variable cho mỗi mention, states là candidate entities. Unary potentials là local scores, pairwise potentials khuyến khích entities liên quan. Message passing trao đổi scores giữa candidate sets; normalize/damp messages để ổn định rồi chọn assignment.

```math
S(e_1,..,e_M)=\sum_i\psi_i(e_i,c_i)+\sum_{i<j}\phi(e_i,e_j),\quad m_{i\to j}(b)=\max_a[\psi_i(a)+\phi(a,b)+\sum_{k\ne j}m_{k\to i}(a)]
```

Global coherence có thể ép mentions ít phổ biến vào chủ đề sai; tài liệu nhiều chủ đề là failure mode. Graph dense tốn O(M²K²); candidate pruning vẫn giới hạn recall. Đánh giá local-only/global cùng candidate sets để tránh nhầm lợi ích retrieval với inference.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Collective entity disambiguation và global coherence](../../docs/assets/papers-v2/nlpv2-017.webp)

*Hình gốc · Figure 1 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/1704.04920#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình local attention mô tả entity-context matching. Kết hợp với phần global inference trong phương pháp; không gọi hình attention là toàn bộ loopy BP graph.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab exhaustive MAP hai mentions để minh họa pairwise potential; full LBP cần update messages nhiều iterations.

Chạy: `python examples/nlpv2/017-global-entity.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
u=torch.tensor([[1.1,1.0],[1.2,1.]])
compat=torch.tensor([[0.,0.],[0.,1.0]])
score=u[0,:,None]+u[1,None,:]+compat
flat=score.argmax();best=(int(flat//2),int(flat%2))
assert best==(1,1)
print('global entity choices:',best)
```

## Câu hỏi và ablation cần tự trả lời

Tạo document có hai topics và xem global weight khi nào gây lỗi; so mean-field, max-product và local-only. Báo accuracy theo ambiguity/candidate count.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1704.04920)
- [PDF gốc](https://arxiv.org/pdf/1704.04920)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-relation](../../projects/nlp-relation/README.md) và chạy [notebook từng bước](../../projects/nlp-relation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
