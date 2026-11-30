# Semantic dependency graphs: multi-head arcs thay tree constraint

> NLPV2 · 003/100 · Syntax, semantics and discourse

## Vấn đề nghiên cứu

Semantic dependency parsing cho phép token có nhiều semantic heads hoặc không có head, nên không áp nguyên ràng buộc syntactic tree. Giữ sai decoder có thể xóa quan hệ đúng.

## Vì sao phương pháp tiếp theo xuất hiện?

Syntactic tree parser → giữ biaffine scorer nhưng thay output space thành graph → sigmoid cho arc existence thay softmax một head → label loss chỉ trên arcs có thật.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Arc matrix[L,L] mô hình hóa edge Bernoulli; relation label distribution có điều kiện edge tồn tại. Multi-head structures khác với multi-label types trên một edge. Mask PAD/self-arcs và xử lý top nodes theo scheme cụ thể. Một graph có thể yêu cầu acyclicity ở annotation, nhưng unconstrained edge decoding không tự enforce điều đó.

```math
p(A_{ij}=1)=\sigma(s_{ij}^{arc}),\quad L=BCE(s^{arc},A)+\lambda\sum_{A_{ij}=1}CE(z_{ij}^{label},r_{ij})
```

Gán mọi non-edge một relation NONE rồi dùng CE là một formulation khác, với imbalance khác. Labeled graph F1 đo edges+labels, không phải LAS của tree. Threshold tuning cần valid graph protocol.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Semantic dependency graphs: multi-head arcs thay tree constraint](../../docs/assets/papers-v2/nlpv2-003.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1807.01396#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc graph example để thấy reentrancy/multiple heads; scorer nhìn giống tree parser nhưng normalization và decoding khác.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Demo cho một dependent có hai heads hợp lệ và masked label loss.

Chạy: `python examples/nlpv2/003-semantic-dependency.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
edge_logits=torch.randn(4,4,requires_grad=True)
gold=torch.zeros(4,4);gold[2,0]=1;gold[2,1]=1
valid=~torch.eye(4,dtype=torch.bool)
edge_loss=F.binary_cross_entropy_with_logits(edge_logits[valid],gold[valid])
labels=torch.randn(4,4,3,requires_grad=True)
label_loss=F.cross_entropy(labels[gold.bool()],torch.tensor([1,2]))
(edge_loss+label_loss).backward()
assert gold[2].sum()==2
print('multi-head dependent',gold[2].tolist())
```

## Câu hỏi và ablation cần tự trả lời

Gắn softmax trên heads thay sigmoid sẽ loại thông tin nào? Khi graph labels rất thưa, sampling negatives ảnh hưởng calibration thế nào?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1807.01396)
- [PDF gốc](https://arxiv.org/pdf/1807.01396)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-parsing](../../projects/nlp-parsing/README.md) và chạy [notebook từng bước](../../projects/nlp-parsing/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
