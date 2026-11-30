# Constituency parsing qua span scoring và CKY inference

> NLPV2 · 002/100 · Syntax, semantics and discourse

## Vấn đề nghiên cứu

Constituency parsing xây cây các phrase spans lồng nhau. Span classifier độc lập có thể dự đoán các spans cắt nhau không tạo cây; CKY đưa cấu trúc hợp lệ vào inference.

## Vì sao phương pháp tiếp theo xuất hiện?

Hand-engineered grammar features → neural span representations → self-attentive context encoder → globally score trees bằng chart dynamic programming. Encoder tốt hơn không loại bỏ tree constraints.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Boundary/fencepost representations tạo span vector từ hiệu hidden ở hai endpoints. MLP cho score từng label của span(i,j). Một binary tree score cộng các span scores, CKY chọn split k tối ưu. Độ phức tạp cubic theo length ở bản naive; labels/unary chains và binarization cần quy tắc riêng khi map về treebank.

```math
V_{ij}=s_{span}(i,j)+\max_{i<k<j}(V_{ik}+V_{kj}),\quad S(T)=\sum_{(i,j,l)\in T}s(i,j,l)
```

Local span accuracy không bằng parse F1; invalid crossing spans có thể làm metric khó đọc. Nếu train structured hinge, loss-augmented inference khác decode thông thường. Tokenization khác treebank boundaries cần được giải trước, đặc biệt punctuation.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Constituency parsing qua span scoring và CKY inference](../../docs/assets/papers-v2/nlpv2-002.webp)

*Hình gốc · Figure 1 · trang PDF 1. [Mở PDF nguồn](https://arxiv.org/pdf/1805.01052#page=1). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Nhìn encoder tạo boundary representations và nơi span score đi vào chart. Chú ý label-null score: có span trong binarized tree nhưng không nhất thiết là constituent thật.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

CKY max-sum nhỏ, lưu backpointers và kiểm tra đã tìm best tree bằng recursion. Chưa gồm neural label scorer hoặc treebank normalization.

Chạy: `python examples/nlpv2/002-constituency.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
n=5; span=torch.randn(n,n+1)
chart={}; back={}
for i in range(n): chart[i,i+1]=span[i,i+1]
for width in range(2,n+1):
    for i in range(n-width+1):
        j=i+width; candidates=[(chart[i,k]+chart[k,j],k) for k in range(i+1,j)]
        best,k=max(candidates,key=lambda v:float(v[0]));chart[i,j]=span[i,j]+best;back[i,j]=k
assert (0,n) in chart
print('best root split',back[0,n],'tree score',chart[0,n].item())
```

## Câu hỏi và ablation cần tự trả lời

Thay max bằng logsumexp sẽ tính đối tượng gì? So greedy best span với chart tree để tìm ví dụ cả hai khác nhau.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1805.01052)
- [PDF gốc](https://arxiv.org/pdf/1805.01052)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-span](../../projects/nlp-span/README.md) và chạy [notebook từng bước](../../projects/nlp-span/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
