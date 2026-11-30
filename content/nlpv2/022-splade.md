# Learned sparse retrieval với vocabulary expansion

> NLPV2 · 022/100 · Retrieval and knowledge access

## Vấn đề nghiên cứu

Sparse retrieval có inverted-index efficiency và lexical exactness nhưng vocabulary mismatch; dense retrieval semantic tốt nhưng khó kết hợp lexical constraints và cần ANN infrastructure.

## Vì sao phương pháp tiếp theo xuất hiện?

BM25 sparse literal terms → learned expansion sparse vectors. SPLADE dùng MLM vocabulary logits để tạo weights cho cả từ có trong document và từ mở rộng có ngữ nghĩa, regularize sparsity để vẫn dùng inverted index.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Mỗi token position sinh logits trên vocabulary V. Nonnegative transform log(1+ReLU(logit)) và pooling theo positions tạo vector V-dimensional; bản gốc khảo sát sum aggregation, các biến thể/max pooling phổ biến phải đọc đúng version. Query/document dot product tạo score. Sparsity L1/FLOPS regularization giảm posting cost, không chỉ số nonzeros mỗi document.

```math
w_j=\sum_i\log(1+\operatorname{ReLU}(z_{ij})),\quad s(q,d)=w_q^Tw_d,\quad L_{FLOPS}=\sum_j(\frac1B\sum_b w_j^{(b)})^2
```

Một term rất phổ biến có posting list dài dù mỗi doc sparse; FLOPS penalty nhắm batch mean activation để hạn chế điều này. Index vocab/encoder phải đồng bộ. So effectiveness–efficiency curves thay một điểm MRR; lexical expansion có thể thêm term sai và tạo semantic drift.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Bảng gốc: Learned sparse retrieval với vocabulary expansion](../../docs/assets/papers-v2/nlpv2-022.webp)

*Bảng gốc · Table 2 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2107.05720#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Bảng expansion trong paper cho thấy document được thêm term nào, trọng số bao nhiêu. Liên hệ trực tiếp từ MLM logits tới vocabulary postings, không đọc sparse như top-k dense coordinates vô nghĩa.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab tạo sparse expansion và FLOPS regularizer trên batch bằng torch; vocab toy chỉ12 dimensions.

Chạy: `python examples/nlpv2/022-splade.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
z=torch.randn(4,7,12,requires_grad=True);w=torch.log1p(F.relu(z)).sum(1)
flops=w.mean(0).square().sum();flops.backward()
assert w.shape==(4,12) and (w>=0).all()
print('vocabulary activation / sparsity loss:',tuple(w.shape),flops.item())
```

## Câu hỏi và ablation cần tự trả lời

So sum/max aggregation và L1/FLOPS cùng retrieval quality; report posting distribution. Kiểm tra expansion terms khi domain shift, đo lexical exact-match queries riêng.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2107.05720)
- [PDF gốc](https://arxiv.org/pdf/2107.05720)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-retrieval](../../projects/nlp-retrieval/README.md) và chạy [notebook từng bước](../../projects/nlp-retrieval/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
