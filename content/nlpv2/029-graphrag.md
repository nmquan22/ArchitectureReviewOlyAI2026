# Graph-based retrieval cho global sensemaking

> NLPV2 · 029/100 · Retrieval and knowledge access

## Vấn đề nghiên cứu

Câu hỏi toàn corpus như “các chủ đề chính là gì” không có một passage gần query chứa đáp án. Similarity top-k có thể chỉ lấy vài cụm cục bộ và bỏ bức tranh chung.

## Vì sao phương pháp tiếp theo xuất hiện?

Local RAG → GraphRAG global summarization. Trích entities/relations, xây graph communities, tạo community summaries rồi dùng map-reduce trả lời query trên nhiều communities. Đây là precomputed organization của corpus, không phải cứ gắn graph database là có cùng phương pháp.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Indexing: chunks→entity/relation extraction→graph→hierarchical community detection→reports. Query-time map community reports thành partial answers cùng usefulness scores, reduce các partial answers trong budget. Global search khác local entity-neighborhood search; context selection và report lineage quyết định groundedness.

```math
G=\operatorname{Extract}(D),\quad C=\operatorname{Communities}(G),\quad a=\operatorname{Reduce}(\{\operatorname{Map}(q,\operatorname{Report}(c))\}_{c\in C})
```

Graph extraction errors có thể hợp nhất entities sai hoặc tạo edge hallucination. Build cost lớn và evaluation “comprehensiveness/diversity” thường cần judges, không so trực tiếp factual EM. Chọn global/local theo query type; summaries không thay raw evidence khi cần exact numbers/quotes.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Graph-based retrieval cho global sensemaking](../../docs/assets/papers-v2/nlpv2-029.webp)

*Hình gốc · Figure 1 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2404.16130#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình hai cột indexing/query-time cho thấy reports được tạo offline rồi map-reduce online. Theo mũi tên từ source documents tới community summaries và final answer.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab community connected-components toy và map evidence lineage; component≠community detection thuật toán paper, chỉ minh họa tổ chức index.

Chạy: `python examples/nlpv2/029-graphrag.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
edges=[(0,1),(1,2),(3,4)];parent=list(range(5))
def find(a):
 while parent[a]!=a:a=parent[a]
 return a
for a,b in edges:parent[find(a)]=find(b)
communities={}
for i in range(5):communities.setdefault(find(i),[]).append(i)
assert sorted(map(len,communities.values()))==[2,3]
print('toy communities with node lineage:',communities)
```

## Câu hỏi và ablation cần tự trả lời

Phân query local/global trước evaluation; so token/cost budget với flat RAG. Inject entity alias collision để xem community/report contamination; giữ source links tới từng claim.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2404.16130)
- [PDF gốc](https://arxiv.org/pdf/2404.16130)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
