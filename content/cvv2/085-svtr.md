# Scene text recognition qua visual mixing không recurrent encoder

> CVV2 · 085/100 · OCR and document structure

## Vấn đề nghiên cứu

OCR không nhất thiết cần recurrent/LM decoder nếu visual feature extractor đã trộn local/global context đủ tốt. CTC decoder đơn giản hấp dẫn cho latency nhưng cần sequence features phân biệt ký tự.

## Vì sao phương pháp tiếp theo xuất hiện?

CNN+BiLSTM+CTC → SVTR visual-only transformer recognition. Local/global mixing blocks xử lý2D character components rồi character relationships; subsampling giảm spatial redundancy trước prediction, giữ recognition không explicit language model.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Image patch embedding tạo2D visual tokens. Các stages dùng local mixing cho patterns ký tự, global mixing cho quan hệ dài; merging/subsampling theo height/width tạo sequence features. Prediction head đưa L×V logits cho CTC, collapse repeats/blanks khi decode. Visual-only là không external LM decoder, không nghĩa representation không học co-occurrence thống kê từ training words.

```math
P(y|I)=\sum_{\pi:\mathcal B(\pi)=y}\prod_tP(\pi_t|F(I)),\quad \mathcal B=\text{remove blanks / merge repeats}
```

CTC input length cần đủ cho target và repeats; width resize quá nhỏ làm alignment bất khả thi. Vocab phải có blank riêng; zero_infinity che infeasible alignment nếu không log count. Local/global sequence và stage depth phải giữ same compute khi ablate. Word accuracy on mixed-length text và latency end-to-end là metrics chính.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Scene text recognition qua visual mixing không recurrent encoder](../../docs/assets/papers-v2/cvv2-085.webp)

*Hình gốc · Figure 2 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2205.00159#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo local/global mixing blocks rồi merging/combining tới prediction. Image tokens2D không được flatten/average sai axis trước CTC.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab nn.CTCLoss với target có repeated character; chứng minh cần blank-separated paths và kiểm tra finite gradient.

Chạy: `python examples/cvv2/085-svtr.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
logits=torch.randn(7,1,5,requires_grad=True);target=torch.tensor([1,1,2]);loss=nn.CTCLoss(blank=0)(logits.log_softmax(-1),target,torch.tensor([7]),torch.tensor([3]));loss.backward()
path=[1,0,1,2,2,0];collapsed=[];prev=None
for a in path:
 if a!=0 and a!=prev:collapsed.append(a)
 prev=a
assert collapsed==[1,1,2]
print('CTC loss / repeated-char decode:',loss.item(),collapsed)
```

## Câu hỏi và ablation cần tự trả lời

Sweep width/stride và compute infeasible CTC cases theo length/repeated chars. Local-only vs global-only vs staged mixing; add LM để xem gain đến từ visual ambiguity hay language prior.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2205.00159)
- [PDF gốc](https://arxiv.org/pdf/2205.00159)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ocr](../../projects/cv-ocr/README.md) và chạy [notebook từng bước](../../projects/cv-ocr/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
