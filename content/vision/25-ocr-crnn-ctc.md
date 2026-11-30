# OCR recognition: CNN → BiLSTM → CTC

> VISION-25 · OCR · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Input crop một dòng hoặc từ, output chuỗi có độ dài thay đổi. CNN giữ trục width thành T bước, feature[B,T,D]; nhãn là dãy character IDs không chứa blank. CTC cần input lengths và target lengths chính xác cho từng sample sau padding.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Classifier mỗi ký tự đã cắt | Cần segment ký tự trước, rất khó khi nét dính. | CTC học alignment đơn điệu không cần boundary ký tự. |
| 2 | CNN + CTC | Mỗi timestep thiếu ngữ cảnh chuỗi. | BiLSTM hoặc transformer encoder trước CTC. |
| 3 | CRNN + CTC | Giả định monotonic và độc lập output có điều kiện còn hạn chế. | Attention decoder khi có dữ liệu/compute đủ. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc OCR recognition: CNN → BiLSTM → CTC](../../docs/assets/diagrams/vision-25.svg)

CNN hạ height gần1, giữ width tương đối dài; pool height→sequence T. BiLSTM nhìn cả hai phía rồi Linear ra V classes gồm blank. CTC cộng xác suất mọi alignment collapse về target: lặp token liền nhau được gộp, sau đó bỏ blank. Muốn đọc “ll” cần alignment có blank hoặc ngăn cách giữa hai l; vì thế T thường phải lớn hơn số ký tự, đặc biệt có ký tự lặp. Không dùng causal decoder mask cho BiLSTM CTC encoder.

## 4. Loss, decoding và metric

CTCLoss nhận log_probs[T,B,V], targets và lengths; log_softmax là bắt buộc. blank ID không xuất hiện trong targets. zero_infinity=True tránh inf làm hỏng run nhưng phải đếm sample không khả thi, không che lỗi length. Metric CER và sequence exact match; WER tùy văn bản và tokenization.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/25-ocr-crnn-ctc.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
encoder=nn.LSTM(32,32,bidirectional=True,batch_first=True)
head=nn.Linear(64,8) # 0 là CTC blank
features=torch.randn(2,12,32)
h,_=encoder(features); logp=head(h).log_softmax(-1).transpose(0,1)
targets=torch.tensor([1,2,2,3,4],dtype=torch.long)
loss=nn.CTCLoss(blank=0,zero_infinity=True)(logp,targets,
    torch.tensor([12,12]),torch.tensor([3,2]))
loss.backward()
assert torch.isfinite(loss)
print(tuple(logp.shape),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Đầu tiên char vocab của train, chuẩn hóa Unicode nhất quán, crop giữ aspect ratio rồi pad width. So greedy CTC với prefix beam chỉ sau model đủ tốt. Đo lỗi theo chiều dài, font/nét mờ và ký tự hiếm. Với chữ Nôm nhiều class, phân tích coverage vocab trước.

## 7. Chẩn đoán failure mode

Toàn blank: LR, class prior, input quá hẹp hoặc target length sai. Lỗi ký tự lặp: T thiếu hoặc greedy collapse sai. Image flip, rotate90 hoặc crop mất ký tự làm target không còn hợp.

## 8. Tự kiểm tra trước khi chuyển bài

Tại sao “letter” cần nhiều timestep hơn số ký tự trong một số alignment? Thứ tự gộp lặp và bỏ blank có quan trọng không?

## 9. Nguồn gốc và tài liệu chính thức

- [CRNN](https://arxiv.org/abs/1507.05717) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [CTCLoss docs](https://docs.pytorch.org/docs/stable/generated/torch.nn.CTCLoss.html) — Shapes, blank và lengths.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ocr](../../projects/cv-ocr/README.md) và chạy [notebook từng bước](../../projects/cv-ocr/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
