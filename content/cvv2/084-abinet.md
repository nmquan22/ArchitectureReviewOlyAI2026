# Iterative vision–language correction cho text recognition

> CVV2 · 084/100 · OCR and document structure

## Vấn đề nghiên cứu

Ảnh chữ bị blur/occlusion có thể cần language context hai phía. Nhưng trộn vision và language quá sớm khiến LM học shortcut từ visual predictions và khó biết tín hiệu nào đáng tin.

## Vì sao phương pháp tiếp theo xuất hiện?

CNN/attention recognizer với implicit LM → ABINet tách autonomous vision model và bidirectional language model, rồi iterative correction/fusion. LM đọc probability distributions dự đoán, có cloze masking tránh copy current character; gradient blocking giữ language learning độc lập phù hợp.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Vision module xuất per-position character probabilities và visual features. Bidirectional cloze network dùng positional queries, attention mask cấm cùng vị trí để dự đoán từ context; probability embeddings mềm giúp giữ uncertainty. Gated fusion trộn visual/language features. Iterations feed refined predictions lại LM; training losses supervise vision, LM và fused outputs. Stop-gradient giữa vision predictions và LM là thiết kế cần kiểm tra trong implementation.

```math
E_t=P_tW_{embed},\quad h_t^{LM}=f(E_{\ne t}),\quad F_t=G_t\odot F_t^V+(1-G_t)\odot F_t^{LM}
```

Bidirectional không được phép nhìn ground truth token hiện tại; self-copy shortcut phá objective. Language correction có thể tạo từ phổ biến sai trên serial numbers, names, mixed scripts. Iteration quá nhiều có confirmation bias. Report difficult/OOV/unseen-language results và gate behavior, không chỉ benchmark dictionary words.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Iterative vision–language correction cho text recognition](../../docs/assets/papers-v2/cvv2-084.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2103.06495#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình vision model, autonomous bidirectional LM và fusion vòng lặp. Mũi tên từ probabilities sang LM khác feed ground-truth characters tại inference.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab soft probability embeddings với diagonal-masked attention, gradient blocking explicit. Không là full BCN vì positional queries/sequence model được giản lược.

Chạy: `python examples/cvv2/084-abinet.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
logit=torch.randn(2,6,20,requires_grad=True);emb=nn.Embedding(20,16);soft=logit.softmax(-1).detach()@emb.weight
q=torch.randn(2,6,16);att=nn.MultiheadAttention(16,4,batch_first=True);mask=torch.eye(6,dtype=torch.bool)
y,w=att(q,soft,soft,attn_mask=mask);y.square().mean().backward()
assert logit.grad is None and emb.weight.grad is not None
assert w.diagonal(dim1=-2,dim2=-1).abs().max()<1e-7
print('cloze diagonal blocked; vision gradient detached')
```

## Câu hỏi và ablation cần tự trả lời

Ablate gradient blocking, cloze mask và iterations riêng; evaluate non-word identifiers. Gate có dựa LM quá nhiều khi image confidence thấp nhưng text là random code không?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2103.06495)
- [PDF gốc](https://arxiv.org/pdf/2103.06495)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ocr](../../projects/cv-ocr/README.md) và chạy [notebook từng bước](../../projects/cv-ocr/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
