# Embedding và pooling: baseline neural rẻ, padding đúng

> NLP-03 · Representation · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Input IDs[B,L], attention mask[B,L] với1 là token hợp lệ. nn.Embedding lookup ID→vector, output[B,L,D]. Pooling tạo feature toàn câu[B,D]. Baseline này chưa hiểu thứ tự, nhưng rất nhanh và có thể mạnh khi nhãn chủ yếu theo tập từ.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | One-hot + linear | Không chia sẻ representation giữa từ và feature thưa lớn. | Embedding học vector nhỏ liên tục. |
| 2 | Mean embeddings | Không phân biệt phủ định/thứ tự, từ quan trọng bị loãng. | Attention pooling hoặc encoder contextual. |
| 3 | FastText-style subword | Hỗ trợ từ hiếm nhờ char n-grams nhưng vẫn ít composition. | TextCNN/BiLSTM khi cần quan hệ cụm từ. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Embedding và pooling: baseline neural rẻ, padding đúng](../../docs/assets/diagrams/nlp-03.svg)

Mean masked = tổng(h·mask)/tổngmask; padding_idx chỉ làm embedding PAD không học, không tự loại padding khỏi mean denominator. Max pooling phải mask padded positions bằng số âm lớn, không bằng0 nếu feature thật âm. Attention pooling học score mỗi token rồi softmax trên valid positions; các weights này là cơ chế gom feature, không tự chứng minh giải thích nhân quả. Không lấy last hidden ở vị trí padded.

## 4. Loss, decoding và metric

CE cho class; BCE cho multi-label; MSE/Huber cho continuous target. Metric không đổi vì đổi representation. Đếm độ dài0 sau preprocessing, tránh chia0. Với document dài, pooled embedding có thể bỏ signal hiếm; check errors theo length.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/03-embedding-pooling.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
ids=torch.tensor([[2,3,4,0],[5,6,0,0]])
mask=ids.ne(0)
emb=nn.Embedding(20,16,padding_idx=0); head=nn.Linear(16,3)
h=emb(ids)
pooled=(h*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
z=head(pooled)
loss=nn.functional.cross_entropy(z,torch.tensor([0,2])); loss.backward()
assert emb.weight.grad[0].abs().sum()==0
print(tuple(pooled.shape),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Train embedding+mean từ đầu để kiểm tra optimizer/data, so TF-IDF. Sau đó attention pooling, rồi sequence encoder. Giữ D64/128 khi data nhỏ. LR embedding có thể khác head nếu pretraining được phép, nhưng mặc định ở đây scratch.

## 7. Chẩn đoán failure mode

Val khác khi batch composition đổi: thường pooling/padding sai. Pad token ID không nhất quán tokenizer/model gây embedding rác. Không dùng pretrained fastText nếu đề cấm external weights.

## 8. Tự kiểm tra trước khi chuyển bài

padding_idx=0 có tự loại PAD khỏi denominator của mean không? Max pooling cần mask bằng0 hay −∞?

## 9. Nguồn gốc và tài liệu chính thức

- [Embedding API](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html) — padding_idx không thay thế masking khi pooling.
- [FastText](https://arxiv.org/abs/1607.04606) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
