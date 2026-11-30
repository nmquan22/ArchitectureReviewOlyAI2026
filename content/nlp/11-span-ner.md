# Span NER: nested entities và candidate pruning

> NLP-11 · Extraction · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Thay vì một tag/token, xét mỗi span(start,end) và dự đoán entity type hoặcNONE. Một token có thể nằm trong nhiều spans nên biểu diễn nested/overlap được. Discontinuous entity cần formulation khác hoặc tập segment, không tự được giải chỉ vì dùng spans.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | BIO flat | Không gán được hai entity overlap trên cùng token. | Span enumeration với independent type prediction. |
| 2 | All spans O(L²) | Nhiều negatives và tốn compute. | Giới hạn width, prune bằng boundary score. |
| 3 | Pruning mạnh | Gold dài hoặc boundary yếu bị mất trước classifier. | Đo oracle candidate recall trước tune type head. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Span NER: nested entities và candidate pruning](../../docs/assets/diagrams/nlp-11.svg)

Span representation có thể concat h_start,h_end,pool(h_start…h_end),width embedding. Enumerate width≤W tạo O(LW) candidates. Sau scoring, chọn threshold hoặc non-overlap constraint theo task; nested task không được dùng NMS loại mọi overlap. Tokenizer offset phải map cả hai boundary về original characters. Candidate pruning đặt upper bound recall: gold span không nằm trong candidates thì head không thể đoán đúng.

## 4. Loss, decoding và metric

CE gồmNONE cho mutually-exclusive type/span; BCE nếu một span có nhiều types theo schema. Negative sampling cần giữ hard negatives và đủ positives. Metric exact span+type F1. Report candidate recall riêng với type classification accuracy.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/11-span-ner.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
h=torch.randn(1,8,16)
spans=[(s,e) for s in range(8) for e in range(s,min(8,s+3))]
features=torch.stack([torch.cat([h[0,s],h[0,e],h[0,s:e+1].mean(0)])
    for s,e in spans])
head=nn.Linear(48,4) # 0=NONE
z=head(features); y=torch.zeros(len(spans),dtype=torch.long)
y[spans.index((1,2))]=2
loss=nn.functional.cross_entropy(z,y); loss.backward()
assert z.shape==(len(spans),4)
print('candidates',len(spans),'loss',float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Đo histogram entity length trước chọnW. Baseline endpoints+width đủ để thử; chỉ thêm span attention sau. So với BIO trên tập không nested để kiểm tra thêm chi phí có đáng. Giữ max_length và tokenizer khi so.

## 7. Chẩn đoán failure mode

F1 trần thấp:W quá ngắn hoặc spans qua SEP/PAD bị lỗi. Overlap outputs sai: decoder constraint không khớp annotation. Đánh giá token F1 không phản ánh nested extraction.

## 8. Tự kiểm tra trước khi chuyển bài

Vì sao candidate recall cần đo trước F1? Nested entity và discontinuous entity có giống nhau không?

## 9. Nguồn gốc và tài liệu chính thức

- [SpERT](https://arxiv.org/abs/1909.07755) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [Span-level ASTE](https://aclanthology.org/2021.acl-long.367/) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-span](../../projects/nlp-span/README.md) và chạy [notebook từng bước](../../projects/nlp-span/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
