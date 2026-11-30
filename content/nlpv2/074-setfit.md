# Data-efficient task learning bằng contrastive sentence pairs

> NLPV2 · 074/100 · Learning, adaptation and optimization

## Vấn đề nghiên cứu

Few-shot label data ít nhưng sentence representations pretrained tốt có thể adapt bằng nhiều pairwise comparisons, tránh prompt-template search.

## Vì sao phương pháp tiếp theo xuất hiện?

Frozen sentence embeddings+classifier→SetFit contrastive fine-tuning từ positive/negative sentence pairs, sau đó train classifier trên adapted embeddings. Hai stages giải representation và decision boundary riêng.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Sample pairs same/different labels, fine-tune SentenceTransformer-style encoder bằng contrastive/similarity objective theo variant. Encode original labeled samples, train logistic regression or differentiable head. Generated pairs không là samples độc lập mới: chúng dùng lại cùng few examples; validation splits phải tạo trước pairing.

```math
L_{pair}=\ell(\operatorname{sim}(f(x_i),f(x_j)),\mathbf1[y_i=y_j]),\quad p(y|x)=\operatorname{Classifier}(f_{adapted}(x))
```

Pair explosion có thể overfit identity, especially labels broad/multi-modal. Classifier calibration và imbalance cần held-out validation. Compare same pretrained encoder/resources with prompt baselines, report sample-seed variance. Lab construct pairs after split, no actual pretrained downloads.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Data-efficient task learning bằng contrastive sentence pairs](../../docs/assets/papers-v2/nlpv2-074.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2209.11055#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Figure2 fine-tune sentence encoder rồi train classification head. Không phải train huge set of pair examples rồi đánh giá pairs cùng originals trong validation.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab pair labels và contrastive similarity regression bằng torch, tách encoder loss khỏi final classifier.

Chạy: `python examples/nlpv2/074-setfit.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(6,16);y=torch.tensor([0,0,0,1,1,1]);i,j=torch.triu_indices(6,6,offset=1);target=(y[i]==y[j]).float();enc=nn.Linear(16,16)
h=F.normalize(enc(x),dim=-1);sim=(h[i]*h[j]).sum(-1);loss=F.mse_loss(sim,target*2-1);loss.backward()
assert len(target)==15
print('positive/negative contrastive pairs:',int(target.sum()),len(target)-int(target.sum()))
```

## Câu hỏi và ablation cần tự trả lời

Frozen/adapted encoder and classifier variants; vary pair sampling under same few labels. Stratify by class multimodality, seed sensitivity and calibration.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2209.11055)
- [PDF gốc](https://arxiv.org/pdf/2209.11055)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
