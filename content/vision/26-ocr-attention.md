# OCR attention decoder: nhìn lại ảnh khi sinh từng ký tự

> VISION-26 · OCR · Ưu tiên B · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Encoder tạo image memory[B,T,D]; decoder nhận prefix ký tự và sinh token tiếp. Nhãn có BOS/EOS/PAD, khác blank của CTC. Chuỗi có thể character-level để ít OOV; không bắt buộc BPE cho OCR.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | CTC | Output ít phụ thuộc chuỗi trước, language context hạn chế. | Autoregressive decoder điều kiện hóa trên prefix. |
| 2 | Attention decoder | Teacher forcing train nhưng inference dùng output của mình. | Đánh giá autoregressive để thấy exposure error. |
| 3 | Transformer OCR | Dễ học language prior và đoán chữ không có trên ảnh. | So CER ký tự hiếm, crop khó và visual evidence. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc OCR attention decoder: nhìn lại ảnh khi sinh từng ký tự](../../docs/assets/diagrams/vision-26.svg)

Decoder masked self-attention nhìn prefix, cross-attention lấy thông tin từ image memory. Train dùng target shifted: input BOS,y1…yN−1, label y1…yN,EOS. Inference bắt đầu BOS và lặp đến EOS hoặc max length. Memory tính một lần; decoder autoregressive không nhận GT tương lai. Các model pretrained TrOCR/recognizers có thể tải weights qua helper; ví dụ dưới chỉ dùng nn.TransformerDecoder khởi tạo ngẫu nhiên và memory giả.

## 4. Loss, decoding và metric

CE theo token, ignore PAD; label smoothing nhỏ chỉ thử sau baseline. Chấm CER/exact match ở inference thực, không dùng teacher-forced token accuracy làm kết luận. Beam có thể cải thiện hoặc làm language bias mạnh hơn; tune beam/length penalty trên val.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/26-ocr-attention.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
V,D=20,32
emb=nn.Embedding(V,D)
dec=nn.TransformerDecoder(nn.TransformerDecoderLayer(D,4,64,
    dropout=0.,batch_first=True),num_layers=2)
head=nn.Linear(D,V)
ids=torch.tensor([[1,5,6,7],[1,8,9,0]])
pos=nn.Embedding(16,D)(torch.arange(4))[None]
mask=torch.triu(torch.ones(4,4,dtype=torch.bool),diagonal=1)
h=dec(emb(ids)+pos,torch.randn(2,12,D),tgt_mask=mask,
    tgt_key_padding_mask=ids.eq(0))
z=head(h); labels=torch.tensor([[5,6,7,2],[8,9,2,0]])
loss=nn.functional.cross_entropy(z.flatten(0,1),labels.flatten(),ignore_index=0)
loss.backward(); print(tuple(z.shape),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Bắt đầu CRNN CTC rồi thử decoder2 layers nếu lỗi ngữ cảnh rõ. Giữ cùng encoder để so objective/decoder. Không chọn vocabulary quá lớn nếu scratch ít data. Đặt max length theo train quantile cộng dư và kiểm tra tỷ lệ bị truncate.

## 7. Chẩn đoán failure mode

EOS quá sớm: length bias, imbalance padding hoặc decoder shift sai. Lặp token: mask/teacher forcing alignment. Ký tự phổ biến thay ký tự hiếm: decoder dựa prior nhiều hơn hình ảnh.

## 8. Tự kiểm tra trước khi chuyển bài

Blank của CTC khác EOS như thế nào? Vì sao teacher-forced accuracy cao chưa đảm bảo CER inference tốt?

## 9. Nguồn gốc và tài liệu chính thức

- [Transformer](https://arxiv.org/abs/1706.03762) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [PyTorch seq2seq tutorial](https://docs.pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html) — Teacher forcing và autoregressive inference.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ocr](../../projects/cv-ocr/README.md) và chạy [notebook từng bước](../../projects/cv-ocr/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
