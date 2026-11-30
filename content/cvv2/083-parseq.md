# Permuted autoregressive scene-text recognition

> CVV2 · 083/100 · OCR and document structure

## Vấn đề nghiên cứu

AR recognizer có language prior trái→phải nhưng khó sửa token đầu dựa vào chữ bên phải. Non-AR nhìn bidirectional nhanh nhưng quality/consistency có thể kém; cần một decoder dùng nhiều factorization orders.

## Vì sao phương pháp tiếp theo xuất hiện?

CTC→attention AR→permutation language modeling trong PARSeq. Train decoder theo permutations target order để học conditional distributions đa dạng, inference có thể AR hoặc non-AR/refinement. Permutation là thứ tự conditioning, không đảo ảnh hoặc xáo ground-truth word thành nhãn mới.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

ViT encode image patches. Decoder dùng position queries và content tokens với attention masks theo permutation; query của target i không được thấy content y_i. Training sample orders, CE trên characters kể cảEOS. Inference AR tạo draft, refinement dùng context từ các vị trí khác để sửa; masks khác nhau cho AR và cloze behavior. Max text length, EOS/padding và character set phải thống nhất.

```math
p(y|I)=\prod_{k=1}^{L}p(y_{\pi_k}|y_{\pi_{<k}},I),\quad M_{ij}=\mathbf1[\operatorname{rank}_\pi(j)<\operatorname{rank}_\pi(i)]
```

Nếu diagonal/current target token lộ vào query thì loss thấp do leakage, không phải OCR giỏi. More permutations tăng training compute; fair comparison cần same data/compute. Language prior có thể “sửa” ID/code hiếm sai dù ảnh đúng, nên báo alphanumeric/OOV cases và word accuracy/edit distance. AR/NAR/refinement latency phải bao gồm iterations và beam nếu dùng.

<!-- OWN_FLOW_START -->
## Sơ đồ cơ chế để đối chiếu

![Sơ đồ giải thích tự vẽ: Permuted autoregressive scene-text recognition](../../docs/assets/flows-v2/cvv2-083.svg)

*Sơ đồ giải thích tự vẽ từ cơ chế trong bài. Các nhánh train/inference cần đọc cùng phần mô tả và hình paper phía dưới.*
<!-- OWN_FLOW_END -->

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Permuted autoregressive scene-text recognition](../../docs/assets/papers-v2/cvv2-083.webp)

*Hình gốc · Fig. 3 · trang PDF 6. [Mở PDF nguồn](https://arxiv.org/pdf/2207.06966#page=6). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo position queries, content stream/masks và image cross-attention. Chú ý một query vị trí i nhìn labels nào theo permutation, tránh đọc decoder thành encoder bidirectional có sẵn target.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab tạo permutation attention mask theo ranks, verify diagonal bị chặn và khác causal natural order; đây là tensor quan trọng nhất để đọc PARSeq.

Chạy: `python examples/cvv2/083-parseq.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
order=torch.tensor([2,0,3,1]);rank=torch.empty_like(order);rank[order]=torch.arange(4)
visible=rank[None,:]<rank[:,None]
assert not visible.diag().any() and int(visible.sum())==6
assert visible[0,2] and not visible[2,0]
print('allowed target-content attention by query row:',visible.int().tolist())
```

## Câu hỏi và ablation cần tự trả lời

One natural order vs sampled permutations; AR draft vs refinement same weights. Test strings không có trong từ điển để đo language-overcorrection; include case-sensitive/diacritics protocol.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2207.06966)
- [PDF gốc](https://arxiv.org/pdf/2207.06966)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ocr](../../projects/cv-ocr/README.md) và chạy [notebook từng bước](../../projects/cv-ocr/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
