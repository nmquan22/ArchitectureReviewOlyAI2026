# Few-shot task adaptation và meta-learned classifiers

> NLPV2 · 072/100 · Learning, adaptation and optimization

## Vấn đề nghiên cứu

Meta-learning NLP tasks có số labels khác nhau và label semantics thay đổi. Fixed classifier head không transfer trực tiếp sang task mới có novel classes.

## Vì sao phương pháp tiếp theo xuất hiện?

MAML-style fixed-head adaptation→LEOPARD meta-learn initialization và parameter generator cho task-specific output classes từ support examples. Learning to adapt bao gồm head generation, không chỉ vài optimizer steps trên shared encoder.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Encode support texts, class-conditioned aggregation/generator tạo output weights/biases cho từng label. Inner-loop adapts classifier/selected shared parameters, outer-loop learns across source tasks. Query examples chỉ dùng meta-objective, không lẫn support labels vào query features. Task sampling/label remapping là protocol quan trọng.

```math
(w_c,b_c)=g_\phi(\{h(x):y=c\}),\quad \theta^\prime=\theta-\alpha\nabla_\theta L_{support},\quad L_{meta}=L_{query}(\theta^\prime)
```

Support/query leakage và source-target task overlap làm gains giả. Few-shot class imbalance thay quality generated head. Meta-training resources lớn hơn target fine-tuning, cần report. Lab class prototypes generating head là simplified interface, không LEOPARD full meta-gradient.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Few-shot task adaptation và meta-learned classifiers](../../docs/assets/papers-v2/nlpv2-072.webp)

*Hình gốc · Figure 1 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1911.03863#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình parameter generator tạo softmax parameters và inner-loop/outer-loop paths. Tách support aggregation khỏi query evaluation để hiểu meta-learning đúng.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab derive variable-class classifier từ labeled support embeddings, target labels không cố định.

Chạy: `python examples/nlpv2/072-leopard.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
h=torch.randn(9,16);labels=torch.tensor([0,0,0,1,1,1,2,2,2]);generator=nn.Linear(16,17)
params=torch.stack([generator(h[labels==c]).mean(0) for c in range(3)]);w,b=params[:,:16],params[:,16];q=torch.randn(4,16);logits=q@w.T+b
assert logits.shape==(4,3)
print('support-generated classifier:',tuple(w.shape))
```

## Câu hỏi và ablation cần tự trả lời

Random head/prototype/generated head same encoder; tasks with different ways/shots. Evaluate source-task held out and target-label permutation invariance.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1911.03863)
- [PDF gốc](https://arxiv.org/pdf/1911.03863)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
