# Unigram tokenization, segmentation uncertainty và subword regularization

> NLPV2 · 061/100 · Multilingual and discrete representation

## Vấn đề nghiên cứu

Tokenization không có duy nhất một segmentation; chọn một BPE path cố định làm model nhạy khoảng trắng/biến thể hiếm và che uncertainty của việc chia từ.

## Vì sao phương pháp tiếp theo xuất hiện?

BPE deterministic→unigram language-model segmentation với subword regularization. Unigram tokenizer gán likelihood cho mọi segmentation hợp lệ; sample nhiều segmentations trong training, dùng best path inference để regularize downstream model.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Train vocabulary từ large candidate set rồi prune theo likelihood loss/EM. Với fixed vocab, dynamic programming tính best segmentation hoặc sampling/lattice methods. Segmentation probability product token probabilities, exponent/temperature điều chỉnh diversity. Tokenizer chỉ train trên allowed corpus và phải freeze trước downstream eval; vocabulary size ảnh hưởng length, không chỉ UNK.

```math
P(s|x)=\frac{\prod_{u\in s}p(u)^\alpha}{\sum_{s^\prime\in S(x)}\prod_{u\in s^\prime}p(u)^\alpha}
```

Sampling tokenization không sửa label alignment tự động cho NER/span tasks; cần remap character offsets. Different segmentation có thể đổi max-length truncation và loss per token, nên compare effective chars/context. PaperBLEU gain theo datasets không bảo đảm mọi task; lab probabilities tiny lattice.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Unigram tokenization, segmentation uncertainty và subword regularization](../../docs/assets/papers-v2/nlpv2-061.webp)

*Hình gốc · Figure 1 · trang PDF 8. [Mở PDF nguồn](https://arxiv.org/pdf/1804.10959#page=8). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Figure kết quả sensitivity theo alpha; liên hệ alpha với distribution trên segmentation lattice, không coi alpha là dropout của Transformer.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab hai segmentations hợp lệ của cùng string, normalize weights và sample bằng torch.multinomial.

Chạy: `python examples/nlpv2/061-unigram.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
seg=[['a','b','c'],['ab','c'],['a','bc']];p={'a':.2,'b':.2,'c':.2,'ab':.15,'bc':.25}
w=torch.tensor([torch.tensor([p[u] for u in s]).prod() for s in seg]);prob=(w**.5);prob=prob/prob.sum();idx=torch.multinomial(prob,8,replacement=True)
assert torch.allclose(prob.sum(),torch.tensor(1.))
print('segmentation probabilities / samples:',prob.tolist(),idx.tolist())
```

## Câu hỏi và ablation cần tự trả lời

So fixed vs sampled segmentation same vocab; đo mean/p95 token lengths và span offset correctness. Byte fallback/UNK policy có che script ngoài training không?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1804.10959)
- [PDF gốc](https://arxiv.org/pdf/1804.10959)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
