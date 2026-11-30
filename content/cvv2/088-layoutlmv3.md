# Document understanding: text, layout và patch alignment

> CVV2 · 088/100 · OCR and document structure

## Vấn đề nghiên cứu

Document tokens có nội dung, vị trí2D và visual appearance. Text-only encoder mất layout, image-only model khó tận dụng OCR tokens có sẵn cho token-level tasks.

## Vì sao phương pháp tiếp theo xuất hiện?

LayoutLM text+boxes→LayoutLMv2 CNN image features→LayoutLMv3 patch embeddings thống nhất text/image masking và word-patch alignment. Mục tiêu pretraining dạy correspondence giữa OCR words và patches, không chỉ concat embeddings.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Text embeddings gồm token/1D/2D bbox positions; image patches có visual/spatial embeddings. Multimodal transformer nhận concatenated sequence. MLM dự đoán masked text, MIM dự đoán discrete visual tokens theo setup, WPA nhận biết word tương ứng image patches có bị mask hay không. Downstream KIE head gắn token labels, detection head dùng visual feature representation; OCR wordpiece alignment cần rõ.

```math
L=L_{MLM}+L_{MIM}+L_{WPA},\quad b_i=(x_0,y_0,x_1,y_1)\in[0,1000]^4
```

Box normalization phải dùng original page dimensions nhất quán sau resize; bbox sai làm spatial semantics hỏng dù text đúng. WPA targets phụ thuộc word-patch overlap/masking; không gọi là token image reconstruction đơn giản. OCR errors và reading-order bias vẫn tồn tại. Split theo templates/vendors giúp kiểm tra generalization, report field/token and document metrics riêng.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Document understanding: text, layout và patch alignment](../../docs/assets/papers-v2/cvv2-088.webp)

*Hình gốc · Figure 3 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2204.08387#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Figure3 có MLM/MIM/WPA heads trên unified transformer, text boxes phía dưới và image patches. Theo correspondence word↔patch thay vì nghĩ model biết alignment tự nhiên chỉ từ concat.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab LayoutLMv3Model từ tiny config và valid normalized boxes; không tải processor/checkpoint, random pixels/tokens chỉ API smoke.

Chạy: `python examples/cvv2/088-layoutlmv3.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
from transformers import LayoutLMv3Config,LayoutLMv3Model
c=LayoutLMv3Config(vocab_size=50,hidden_size=24,num_hidden_layers=1,num_attention_heads=4,intermediate_size=48,coordinate_size=4,shape_size=4,input_size=32,patch_size=8,max_position_embeddings=64)
m=LayoutLMv3Model(c).eval();ids=torch.tensor([[1,7,8,2]]);box=torch.tensor([[[0,0,0,0],[10,20,200,60],[250,20,500,60],[1000,1000,1000,1000]]])
with torch.no_grad():o=m(input_ids=ids,bbox=box,pixel_values=torch.rand(1,3,32,32))
assert o.last_hidden_state.shape==(1,21,24)
print('text + image tokens:',tuple(o.last_hidden_state.shape))
```

## Câu hỏi và ablation cần tự trả lời

Text-only, text+layout, text+image, full pretraining ablations giữ data. Shuffle boxes/reading order và OCR corruption để phân tích reliance; test unseen document templates.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2204.08387)
- [PDF gốc](https://arxiv.org/pdf/2204.08387)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ocr](../../projects/cv-ocr/README.md) và chạy [notebook từng bước](../../projects/cv-ocr/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
