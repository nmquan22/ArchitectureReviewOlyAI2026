# Cascade relation extraction và overlapping triples

> NLPV2 · 011/100 · Structured information extraction

## Vấn đề nghiên cứu

Một câu có thể chứa nhiều triples chung subject/object; sequence tagging một nhãn mỗi token không biểu diễn đủ entity pair overlap. Ví dụ một người vừa sinh ở vừa sống tại cùng thành phố.

## Vì sao phương pháp tiếp theo xuất hiện?

Pipeline NER rồi relation classifier chịu lỗi lan truyền. Joint tagging phẳng khó encode overlapping triples. CasRel factorize theo subject: tìm subjects trước, rồi điều kiện hóa mỗi subject để tìm object spans theo từng relation. Relation được xem là mapping subject→objects, không phải label chung của toàn câu.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Encoder tạo H∈R^(L×d). Hai sigmoid heads tìm start/end subjects. Với mỗi subject đã chọn, pooling biên tạo subject vector, cộng vào token hidden; các heads object-start/end có R channels. Decode ghép biên hợp lệ cho từng relation và subject. Train thường dùng subject ground truth để điều kiện, test phải dùng subject dự đoán.

```math
p(\mathcal T|x)=\prod_s p(s|x)\prod_r p(o|s,r,x),\quad h_i^{(s)}=h_i+g(h_{s_b},h_{s_e})
```

BCE multi-label phù hợp vì một token có thể mở nhiều relation outputs. Nhưng subject detection miss làm mất mọi triples downstream; start/end độc lập còn có ambiguity khi nhiều spans cùng relation. Metric exact triple F1 phải thống nhất entity text/span và duplicate handling. Đừng đo chỉ relation accuracy khi entities đã được cho.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Cascade relation extraction và overlapping triples](../../docs/assets/papers-v2/nlpv2-011.webp)

*Hình gốc · Figure 2 · trang PDF 5. [Mở PDF nguồn](https://arxiv.org/pdf/1909.03227#page=5). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo subject tagger trước rồi relation-specific object taggers. Mỗi subject mở một lần điều kiện hóa mới; không đọc hình thành một head độc lập trên toàn câu.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab subject-conditioned relation heads và masked BCE; giữ dimensions L×R rõ ràng.

Chạy: `python examples/nlpv2/011-casrel.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
h=torch.randn(2,9,24);sub=(h[:,2]+h[:,3])/2
head=nn.Linear(24,6);logits=head(h+sub[:,None])
target=torch.zeros_like(logits);target[:,6,2]=1
mask=torch.tensor([[1]*8+[0],[1]*9]).bool()
loss=(F.binary_cross_entropy_with_logits(logits,target,reduction='none')*mask[:,:,None]).sum()/(mask.sum()*6)
loss.backward();assert head.weight.grad is not None
print('object relation logits:',tuple(logits.shape))
```

## Câu hỏi và ablation cần tự trả lời

So oracle-subject và predicted-subject F1 để tách bottleneck; phân nhóm normal / entity overlap / entity-pair overlap. Nếu nhiều object spans dùng chung starts/ends thì decoder có ghép nhầm không?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1909.03227)
- [PDF gốc](https://arxiv.org/pdf/1909.03227)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-relation](../../projects/nlp-relation/README.md) và chạy [notebook từng bước](../../projects/nlp-relation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
