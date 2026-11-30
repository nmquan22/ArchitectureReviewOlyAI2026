# Spatial reasoning: relation graph và message passing có điều kiện

> NLP-21 · QA · Ưu tiên B · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Graph nodes là entities; edges là quan hệ nhưleft-of,inside,above với direction. Graph có thể từ annotation cho phép hoặc model trích xuất. Nếu tự parse không chính xác, graph reasoning tốt vẫn bị giới hạn bởi extraction recall.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Text CLS answer | Khó học composition quan hệ qua nhiều câu. | Giữ entity embeddings và explicit/latent edges. |
| 2 | Message passing không phân loại relation | Gộp left/right giống nhau làm mất geometry. | Relation-specific transforms, inverse edges và question conditioning. |
| 3 | Nhiều graph layers | Oversmoothing, lỗi edge truyền xa. | Residual/gating và kiểm tra theo hop count. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Spatial reasoning: relation graph và message passing có điều kiện](../../docs/assets/diagrams/nlp-21.svg)

Một bướcR-GCN-style: h_i′=σ(W_selfh_i+ΣrΣj∈Nr(i) αijrW_rh_j). Direction phải nhất quán; left(A,B) vàright(B,A) có thể là inverse theo ontology nhưng không suy ra mọi relation symmetric. GAT học attention weight trên neighbors, không tự tạo luật hình học đúng. Question query có thể chọn relevant edge types. K steps truyền information quaK-hop graph paths nhưng không bảo đảm suy luận logic chính xácK bước.

## 4. Loss, decoding và metric

Supervised answer loss; relation auxiliary loss chỉ nếu nhãn hợp lệ được cho hoặc tạo không leakage. BCE/CE theo edge schema. Evaluate predicted graph end-to-end, oracle graph chỉ diagnostic. Constraint consistency checks hữu ích nhưng chỉ dùng các luật thực sự đúng như transitivity củaleft trong setting phù hợp, không suy diễn overlap.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/21-graph-multihop.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
h=torch.randn(3,16)
# source→target edges, relation0/1 khác nhau.
src=torch.tensor([0,1,2]); dst=torch.tensor([1,2,1]); rel=torch.tensor([0,0,1])
weights=nn.Parameter(torch.randn(2,16,16)*.1)
self_map=nn.Linear(16,16)
messages=torch.einsum('ed,edh->eh',h[src],weights[rel])
agg=torch.zeros_like(h).index_add(0,dst,messages)
out=torch.relu(self_map(h)+agg)
loss=out.square().mean(); loss.backward()
assert out.shape==(3,16)
print(tuple(out.shape),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Bắt đầu pairrelation feature nhẹ trên encoder hiện tại. Sau đó 2 message-passing steps, giữ tokenizer và budget. Tạo toyexamples known composition để debug orientation. Nếu graph parser accuracy thấp, ưu tiên extraction thay vì4–6layers reasoning.

## 7. Chẩn đoán failure mode

Left/right đảo: edge index convention source→target. Gold graphscore rất cao nhưng predictedgraph thấp: bottleneck parser. Graph toàn connect không còn bias cấu trúc, có thể chỉ là attention đắt hơn.

## 8. Tự kiểm tra trước khi chuyển bài

K graph layers có đảm bảo đúng K-hop logic không? Khi nào relation inverse hợp lệ và khi nào relation symmetric?

## 9. Nguồn gốc và tài liệu chính thức

- [Graph Attention Networks](https://arxiv.org/abs/1710.10903) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [SpartQA](https://arxiv.org/abs/2104.05832) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-candidates](../../projects/nlp-candidates/README.md) và chạy [notebook từng bước](../../projects/nlp-candidates/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
