# Linear attention qua positive random features

> NLPV2 · 054/100 · Sequence architectures and memory

## Vấn đề nghiên cứu

Softmax attention cần materialize QKᵀ hoặc kernels quadratic. Muốn associativity để tính linear theo sequence length nhưng vẫn gần softmax kernel với variance kiểm soát.

## Vì sao phương pháp tiếp theo xuất hiện?

Kernelized linear attention→Performer FAVOR+ dùng positive orthogonal random features xấp xỉ exp(qᵀk). Positive features tránh denominator cancellations, orthogonality giảm estimator variance so IID random projections.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

φ(q),φ(k)∈R^m sao cho inner product approximates softmax kernel. Tính S=Σφ(k_j)v_jᵀ và z=Σφ(k_j), output φ(q)ᵀS/(φ(q)ᵀz). Causal version dùng prefix sums, không aggregate future. Stabilization và feature dimension quyết định approximation. Không phải ELU+1 linear attention nào cũng là FAVOR+.

```math
y_i=\frac{\phi(q_i)^T\sum_j\phi(k_j)v_j^T}{\phi(q_i)^T\sum_j\phi(k_j)}
```

Finite random features gây approximation error, sharp attention khó hơn diffuse. Train-from-scratch và replacing pretrained attention là settings khác. Memory O(md) state vẫn có dependence feature/head dimensions. Lab dùng positive IID random features, chưa orthogonal FAVOR+ complete; kiểm tra associative equality của approximate kernel.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Linear attention qua positive random features](../../docs/assets/papers-v2/nlpv2-054.webp)

*Hình gốc · Figure 1 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2009.14794#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình đổi thứ tự nhân từ L×L sang m-dimensional summaries. Chú ý denominator normalization và positive features, không chỉ bỏ softmax rồi nhân Q(KᵀV).

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab exact agreement giữa explicit kernel attention và associative computation dùng cùng random features.

Chạy: `python examples/nlpv2/054-performer.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
q=torch.randn(6,8)*.2;k=torch.randn(7,8)*.2;v=torch.randn(7,5);omega=torch.randn(8,32)
def phi(x):return torch.exp(x@omega-x.square().sum(-1,keepdim=True)/2)/32**.5
pq,pk=phi(q),phi(k);kernel=pq@pk.T
explicit=(kernel@v)/kernel.sum(1,keepdim=True);assoc=(pq@(pk.T@v))/(pq@pk.sum(0))[:,None]
assert torch.allclose(explicit,assoc,atol=1e-5)
print('associative feature attention error:',(explicit-assoc).abs().max().item())
```

## Câu hỏi và ablation cần tự trả lời

Vary m và attention sharpness, compare error/runtime/quality. Causal prefix implementation phải match explicit triangular kernel attention; test no future leakage.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2009.14794)
- [PDF gốc](https://arxiv.org/pdf/2009.14794)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
