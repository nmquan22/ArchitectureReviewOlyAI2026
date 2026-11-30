# MLM trong domain: dùng unlabeled text có đáng ngân sách?

> NLP-31 · Learning strategy · Ưu tiên B · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Có corpus train chưa nhãn hoặc text của training data. MLM ngẫu nhiên che một sốtoken rồi dự đoán chúng dựa context hai phía. Đây là pretraining tự làm trong domain, không đồng nhất với tải weights ngoài. Chỉ dùng corpus mà rules cho phép.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Supervised scratch | Ít label nên embedding/context chưa học tốt. | MLM tận dụng text không nhãn. |
| 2 | MLM trước downstream | Tốn thời gian và objective khác metric đích. | So tổngbudget với train supervised lâu hơn. |
| 3 | Mask token đơn lẻ | Subwordleak hoặc chưa họcphrase/entity. | Whole-word/span masking nếu task và corpus phù hợp. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

BERT-style MLM chọn một subset token; phần lớn đổi thành MASK, một phần giữ nguyên hoặc thay token ngẫu nhiên để giảm mismatch. Tỷ lệ là recipe cần kiểm tra, không phải luật cố định của mọi MLM. Labels −100 cho token không được dự đoán; special tokens và PAD không được chọn.

Dynamic masking tạo mask khác mỗi epoch. Whole-word masking cần word mapping đúng, span masking phù hợp khi muốn học cụm từ. MLM encoder dùng context trái và phải, không áp causal mask. Tokenizer và embedding phải giữ đúng cùng vocab ID mapping khi chuyển sang downstream.

## 4. Loss, decoding và metric

CE chỉ trên masked positions. MLM loss giảm không bảo đảm downstream tăng. Báo downstream F1/RMSE và tổng thời gian gồm pretraining. Không dùng text trùng train để đánh giá khả năng tổng quát, và không lấy test corpus vào pretraining nếu rules không cho phép.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/31-mlm-domain-pretraining.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from transformers import BertConfig,BertForMaskedLM
cfg=BertConfig(vocab_size=40,hidden_size=32,num_hidden_layers=1,
    num_attention_heads=4,intermediate_size=64,pad_token_id=0)
m=BertForMaskedLM(cfg)
ids=torch.tensor([[2,5,6,7,3,0],[2,8,9,10,3,0]])
labels=torch.full_like(ids,-100); labels[:,2]=ids[:,2]
masked=ids.clone(); masked[:,2]=4 # MASK id=4 trong toy vocab
out=m(input_ids=masked,attention_mask=ids.ne(0),labels=labels)
out.loss.backward(); assert out.logits.shape==(2,6,40)
print(float(out.loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Ưu tiên baseline supervised. Nếu corpus chưa nhãn đủ lớn và task cần domain knowledge, thử MLM ngắn rồi fine-tune. Lưu checkpoint và ghi corpus đã dùng cho mỗi fold. So MLM+supervised với supervised chạy lâu hơn trong cùng tổng 5 giờ.

## 7. Chẩn đoán failure mode

Mask mọi token khiến objective khác và rất khó. Batch nhỏ có thể không chọn token nào: cần đảm bảo ít nhất một valid masked position để tránh loss NaN. Freeze random backbone rồi chỉ học MLM head không học được representation mong muốn.

## 8. Tự kiểm tra trước khi chuyển bài

MLM có cần causal mask không? So pretraining có lợi phải tính thời gian theo cách nào?

## 9. Nguồn gốc và tài liệu chính thức

- [BERT paper](https://arxiv.org/abs/1810.04805) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [HF MLM guide](https://huggingface.co/docs/transformers/tasks/masked_language_modeling) — Collator masking và labels.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
