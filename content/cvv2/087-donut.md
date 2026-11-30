# OCR-free document parsing và serialized structure

> CVV2 · 087/100 · OCR and document structure

## Vấn đề nghiên cứu

Document understanding pipeline OCR→layout→semantic parser tích lũy lỗi và cần nhiều annotation formats/languages. Một model trực tiếp image→structured output có thể bỏ OCR engine riêng nhưng phải học cả đọc và schema.

## Vì sao phương pháp tiếp theo xuất hiện?

OCR-dependent document models → Donut Swin encoder + autoregressive decoder sinh serialized structured data. Synthetic document pretraining dạy đọc/format, task-specific fine-tuning gắn output schema. OCR-free chỉ nghĩa không gọi OCR engine bên ngoài, model vẫn phải nhận ra text.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Encoder xử lý document image resolution cao; decoder nhận task prompt và previous output tokens, cross-attend visual features. JSON-like schema được linearize bằng special keys/tokens; train teacher forcing, parse generated sequence thành fields. Image text content và field relations cùng đi qua generation; output validation xử lý missing/duplicate/malformed fields.

```math
p(\mathrm{structure}|I,task)=\prod_tp(y_t|y_{<t},E(I),task)
```

Long receipts/documents có small fonts và output dài; resolution/token budget là bottleneck. Valid JSON có thể chứa hallucinated field values; schema constraints chỉ sửa syntax. Evaluate field exact/F1/tree metrics cùng value grounding và latency. Pretraining corpus/language coverage là resource lớn; không hứa scratch vài giờ đạt paper.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: OCR-free document parsing và serialized structure](../../docs/assets/papers-v2/cvv2-087.webp)

*Hình gốc · Fig. 2 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2111.15664#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình OCR-dependent so OCR-free pipeline; đây là cấp hệ thống. Đọc architecture Swin+decoder và schema serialization để hiểu model phải tự học những gì OCR engine trước đây đảm nhiệm.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab schema serialization roundtrip bằng stdlib JSON và structural validation; encoder-decoder library interface xem TrOCR mini-lab, schema correctness cần test riêng.

Chạy: `python examples/cvv2/087-donut.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
import json
record={'total':'120000','items':[{'name':'tea','price':'20000'}]};tokens=json.dumps(record,ensure_ascii=False)
parsed=json.loads(tokens)
assert set(parsed)=={'total','items'} and isinstance(parsed['items'],list)
def valid(x):return isinstance(x.get('total'),str) and all(set(i)=={'name','price'} for i in x.get('items',[]))
assert valid(parsed)
print('structured target:',tokens)
```

## Câu hỏi và ablation cần tự trả lời

So OCR-text pipeline và image-to-JSON same field evaluator; partition errors đọc sai/schema sai/hallucination. Kiểm tra resolution, multilingual fonts và long-output truncation.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2111.15664)
- [PDF gốc](https://arxiv.org/pdf/2111.15664)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ocr](../../projects/cv-ocr/README.md) và chạy [notebook từng bước](../../projects/cv-ocr/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
