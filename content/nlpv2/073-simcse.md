# Sentence contrastive learning, dropout views và anisotropy

> NLPV2 · 073/100 · Learning, adaptation and optimization

## Vấn đề nghiên cứu

Pretrained sentence mean/[CLS] embeddings thường anisotropic, cosine similarity không phản ánh semantic similarity đủ tốt. Supervised sentence pairs ít data.

## Vì sao phương pháp tiếp theo xuất hiện?

MLM embeddings→SimCSE contrastive sentence embeddings. Unsupervised variant dùng cùng sentence hai forward dropout khác nhau làm positive; other batch sentences negatives. Supervised variant uses entailment positives/contradiction hard negatives, phải tách settings.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Two stochastic views qua shared encoder và pooling, normalize embeddings, similarity matrix cross-view với temperature. CE target diagonal vì cùng sentence pair, không phải self-similarity trong cùng view. Dropout là minimal augmentation giữ semantics; tắt dropout làm views identical và giảm learning signal theo nghiên cứu.

```math
L_i=-\log\frac{\exp(\operatorname{sim}(h_i,h_i^+)/\tau)}{\sum_j\exp(\operatorname{sim}(h_i,h_j^+)/\tau)}
```

False negatives nếu batch contains paraphrases; hard negative contradictions có lexical overlap nhưng not semantic same. STS correlation không hoàn toàn đại diện retrieval/clustering quality. Pooling train/inference recipe phải consistent. Lab dropout views and contrastive CE synthetic vectors.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Sentence contrastive learning, dropout views và anisotropy](../../docs/assets/papers-v2/nlpv2-073.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2104.08821#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình unsupervised vs supervised contrastive pairs; cùng input sentence và two dropout masks không phải hai randomly shuffled sentences.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab same source vectors qua dropout hai lần, gradients với in-batch positives diagonal.

Chạy: `python examples/nlpv2/073-simcse.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(8,24);enc=nn.Sequential(nn.Linear(24,24),nn.Dropout(.2));a=F.normalize(enc(x),dim=-1);b=F.normalize(enc(x),dim=-1)
loss=F.cross_entropy(a@b.T/.1,torch.arange(8));loss.backward()
assert not torch.equal(a,b)
print('dropout contrastive loss:',loss.item())
```

## Câu hỏi và ablation cần tự trả lời

Dropout0/.1/.3, temperature sweep và batch-size controls. Measure alignment/uniformity and downstream STS/retrieval separately, check duplicate negatives.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2104.08821)
- [PDF gốc](https://arxiv.org/pdf/2104.08821)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
