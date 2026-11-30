# Recursive retrieval qua clustered document summaries

> NLPV2 · 028/100 · Retrieval and knowledge access

## Vấn đề nghiên cứu

Chunk retrieval giỏi câu hỏi local nhưng khó câu hỏi cần tổng hợp toàn tài liệu. Một chunk nhỏ không có đủ context cho summary-level concepts.

## Vì sao phương pháp tiếp theo xuất hiện?

Flat chunks → hierarchical retrieval. RAPTOR cluster text chunks theo semantic similarity, summarize clusters, rồi lặp lên cấp cao. Query có thể truy xuất cả leaf text và abstractions, bridge local evidence và global themes.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Embed leaf chunks, giảm chiều/soft clustering theo pipeline paper, summarize mỗi cluster bằng model; embeddings summaries tạo level kế. Tree traversal hoặc collapsed-tree retrieval tìm nodes. Một leaf có thể thuộc nhiều clusters vì soft assignment; không giả thiết cây strict disjoint. Summaries phải giữ links tới source leaves để kiểm chứng.

```math
N^{l+1}_j=\operatorname{Summarize}(\{N_i^l:i\in C_j\}),\quad R(q)=\operatorname{TopK}_{n\in\cup_lN^l}\operatorname{sim}(q,n)
```

Index construction có generation cost và hallucination summaries; evidence precision không tự tăng vì node cao bao quát. Answer metric nên so với flat retrieval cùng total retrieved tokens, không chỉ cùng k. Refresh document yêu cầu cập nhật ancestor summaries; source trace cần giữ lineage.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Recursive retrieval qua clustered document summaries](../../docs/assets/papers-v2/nlpv2-028.webp)

*Hình gốc · Figure 2 · trang PDF 5. [Mở PDF nguồn](https://arxiv.org/pdf/2401.18059#page=5). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc tree construction và hai retrieval modes; summary nodes là artifacts được tạo trước query, không phải answer summary mới ở mỗi bước.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab hierarchical node retrieval trên synthetic embeddings với explicit source lineage; chưa clustering/summarization.

Chạy: `python examples/nlpv2/028-raptor.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
leaf=F.normalize(torch.randn(6,16),dim=-1);parent=F.normalize(torch.stack([leaf[:3].mean(0),leaf[3:].mean(0)]),dim=-1)
allnodes=torch.cat([leaf,parent]);q=parent[0]
ids=(allnodes@q).topk(3).indices.tolist();lineage={6:[0,1,2],7:[3,4,5]}
sources=sorted(set(j for i in ids for j in lineage.get(i,[i])))
assert all(0<=i<6 for i in sources)
print('retrieved nodes / source leaves:',ids,sources)
```

## Câu hỏi và ablation cần tự trả lời

So flat/hierarchy cùng retrieved token count và generation model. Đánh giá factual fidelity của summaries theo level; thử source update để đo stale ancestor errors.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2401.18059)
- [PDF gốc](https://arxiv.org/pdf/2401.18059)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
