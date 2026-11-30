# Cross-lingual word alignment và orthogonal mapping

> NLPV2 · 067/100 · Multilingual and discrete representation

## Vấn đề nghiên cứu

Word embeddings hai languages có thể biểu diễn geometry tương tự nhưng axes xoay khác. Nearest neighbor trực tiếp không có ý nghĩa trước alignment và high-dimensional hubness làm vài words được chọn quá nhiều.

## Vì sao phương pháp tiếp theo xuất hiện?

Supervised bilingual mapping→MUSE adversarial initialization + iterative Procrustes refinement, CSLS giảm hubness khi retrieve translations. Orthogonal mapping giữ monolingual geometry tốt hơn arbitrary linear transform.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Discriminator phân biệt mapped-source và target embeddings; mapper học gây nhầm. Synthetic bilingual dictionary từ mutual nearest/CSLS dùng closed-form orthogonal Procrustes W=UVᵀ theo orientation chosen. CSLS trừ local neighborhood density hai phía. Isomorphism assumption mạnh, không đúng mọi language/data regime.

```math
W^*=\arg\min_{W^TW=I}\|XW-Y\|_F^2,\quad CSLS(x,y)=2\cos(x,y)-r_T(x)-r_S(y)
```

Adversarial alignment có thể unstable/không identifiable; numbers/cognates/shared scripts làm task dễ hơn nhưng cần nêu resource. Frequency/domain mismatch phá geometry. Evaluate bilingual lexicon precision@k và downstream, separate supervised/unsupervised init. Lab Procrustes recovered rotation.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Cross-lingual word alignment và orthogonal mapping](../../docs/assets/papers-v2/nlpv2-067.webp)

*Hình gốc · Figure 1 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1710.04087#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình adversarial alignment→refinement→dictionary retrieval; theo bước CSLS để hiểu geometry alignment và nearest-neighbor retrieval là hai vấn đề khác.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab orthogonal map closed form và held-in reconstruction (toy exact relation, không language benchmark).

Chạy: `python examples/nlpv2/067-muse.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(50,12);q,_=torch.linalg.qr(torch.randn(12,12));y=x@q
u,s,vh=torch.linalg.svd(x.T@y);w=u@vh
assert torch.allclose(x@w,y,atol=1e-5) and torch.allclose(w.T@w,torch.eye(12),atol=2e-6)
print('orthogonal mapping residual:',(x@w-y).norm().item())
```

## Câu hỏi và ablation cần tự trả lời

Cosine vs CSLS across frequency bins; train on unequal monolingual corpora. Multiple random initializations để kiểm tra instability, avoid cherry-pick using test dictionary.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1710.04087)
- [PDF gốc](https://arxiv.org/pdf/1710.04087)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
