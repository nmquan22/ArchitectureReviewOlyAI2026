# ABSA sentiment cho aspect đã biết: target-aware encoder

> NLP-13 · ABSA · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

“Food is great but service is slow”: sentiment củafood vàservice khác nhau. Aspect được cho sẵn thì ASC là classification có điều kiện, không phải extraction. Nếu chỉ có aspect category mà không có span, không giả vờ span annotation tồn tại.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Sentence sentiment CLS | Một nhãn chung không trả lời đúng từng aspect. | Input text-aspect pair hoặc aspect markers. |
| 2 | Pair cross-encoder | Aspect có thể xuất hiện nhiều lần hoặc bị implicit. | Span pooling khi có offset; category embedding khi không có span. |
| 3 | Target-aware head | Nhầm opinion liên quan tới aspect gần nhất. | Cross-attention target→tokens hoặc pair reasoning. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc ABSA sentiment cho aspect đã biết: target-aware encoder](../../docs/assets/diagrams/nlp-13.svg)

Cách1[CLS]text[SEP]aspect[SEP]→CLS head. Cách2 đánh dấu đúng mention bằng[ASP]…[/ASP] và pool span. Cách3 query từ aspect embedding attention tới sentence để lấy opinion evidence. Nếu aspect string xuất hiện 2 lần, text.find lấy occurrence đầu có thể sai annotation; dùng offset gốc hoặc liệt kê occurrences theo schema. Markers giúp role boundary khi model học được, không có nghĩa marker mang semantics sẵn từ pretrained.

## 4. Loss, decoding và metric

CE positive/neutral/negative, macro-F1 hoặc accuracy theo đề. Khi implicit aspects, cần NULL representation riêng thay vì lấy hiddenPAD. Chia split theo sentence để cùng câu hai aspect không rơi train/val nếu muốn đánh giá câu mới.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/13-absa-target.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
h=torch.randn(2,7,32)
mask=torch.tensor([[0,1,1,0,0,0,0],[0,0,0,0,1,0,0]],dtype=torch.float)
aspect=(h*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
query=nn.Linear(32,32)(aspect)[:,None]
context,_=nn.MultiheadAttention(32,4,batch_first=True)(query,h,h)
z=nn.Linear(64,3)(torch.cat([aspect,context[:,0]],-1))
loss=nn.functional.cross_entropy(z,torch.tensor([2,0])); loss.backward()
assert z.shape==(2,3)
print(float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

So plain text+aspect với registered pair separators, rồi thêm span pooling. Đây là ablation sát câu hỏi trước của bạn về[SEP]. Giữ tokenizer và budget; báo theo explicit/implicit và câu nhiều aspect.

## 7. Chẩn đoán failure mode

Hai aspect cùng câu bị dự đoán giống nhau: target signal chưa vào head. Aspect mask toàn0: offset/token mapping. Case-sensitive task không normalize output tùy ý.

## 8. Tự kiểm tra trước khi chuyển bài

Một câu có hai aspect khác sentiment thì sentence CLS ngây thơ sai ở đâu? Implicit aspect cần representation gì?

## 9. Nguồn gốc và tài liệu chính thức

- [Transformers: BERT API](https://huggingface.co/docs/transformers/model_doc/bert) — BertConfig và model(config) khởi tạo ngẫu nhiên, không tải checkpoint.
- [DimABSA: đặc tả chính thức](https://dimabsa.github.io/DimABSA2026/) — Nguồn chuẩn cho schema, thang VA và evaluator; dùng scorer của ban tổ chức khi chấm thật.
- [SemEval2014 ABSA](https://aclanthology.org/S14-2004/) — Phân biệt aspect term/category và sentiment subtasks.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
