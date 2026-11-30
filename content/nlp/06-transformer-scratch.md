# Transformer encoder từ đầu: cấu hình nhỏ và mask đúng

> NLP-06 · Encoder · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Đầu vàoIDs[B,L], mask1 hợp lệ, output hidden[B,L,D]. Dùng thư viện BERT architecture không có nghĩa dùng BERT pretrained: BertModel(BertConfig(...)) khởi tạo ngẫu nhiên, chưa biết ngôn ngữ. Tokenizer phải train và save riêng.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | BiLSTM | Tính tuần tự, đường tương tác xa qua nhiều bước. | Self-attention nối mọi token trong một layer. |
| 2 | Transformer encoder | Chi phí theo L² và dễ thiếu data khi scratch. | Giảm sequence/model, dùng tokenization/candidate formulation hợp lý. |
| 3 | Encoder chung | Representation tốt chưa đủ nếu output structure sai. | Gắn head theo sentence/token/span/pair/candidate. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Transformer encoder từ đầu: cấu hình nhỏ và mask đúng](../../docs/assets/diagrams/nlp-06.svg)

Token embedding + position + segment tạo[B,L,D]. Q,K,V chia heads, scores=QKᵀ/√dh; mask loại PAD keys rồi softmax; attention output nối heads→projection; FFN xử lý mỗi token với cùng weights. Residual+LayerNorm hỗ trợ tối ưu. PyTorch src_key_padding_mask True thường là “bỏ”, HF attention_mask1 là “giữ”: đọc đúng API. Encoder bidirectional không cần causal mask cho classification/NER.

## 4. Loss, decoding và metric

Scratch có thể train trực tiếp supervised; không bắt buộc MLM trước. Head loss phụ thuộc task. AdamW, warmup và clipping là điểm xuất phát, không thay validation. Hidden size phải chia hết num_heads. Với L tăng2 lần, score attention memory tăng khoảng4 lần.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/06-transformer-scratch.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from transformers import BertConfig,BertModel
cfg=BertConfig(vocab_size=100,hidden_size=32,num_hidden_layers=2,
    num_attention_heads=4,intermediate_size=64,max_position_embeddings=64,
    pad_token_id=0)
m=BertModel(cfg)
ids=torch.tensor([[2,5,6,3,0],[2,7,8,9,3]])
h=m(input_ids=ids,attention_mask=ids.ne(0)).last_hidden_state
mask=ids.ne(0)[...,None]
pooled=(h*mask).sum(1)/mask.sum(1)
assert h.shape==(2,5,32)
print(tuple(h.shape),tuple(pooled.shape))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Khởi đầu2–4 layers,D128–256,heads4–8, max_length theo data, thử nhỏ trước BERT-base. So TF-IDF/BiLSTM cùng thời lượng. Chỉ tăng depth nếu underfit còn rõ và throughput đủ. Giữ log tokenizer coverage và truncated target count.

## 7. Chẩn đoán failure mode

NaN: LR cao, mask toàn PAD, AMP overflow. Classification CLS chưa học được: thử masked mean. Train from_pretrained vô tình tải ckpt là vi phạm constraint nếu đề cấm; config constructor tránh chuyện đó.

## 8. Tự kiểm tra trước khi chuyển bài

HF attention_mask và PyTorch key_padding_mask đảo nghĩa ở đâu? Dùng BERT library scratch có học sẵn ngôn ngữ không?

## 9. Nguồn gốc và tài liệu chính thức

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [Transformers: BERT API](https://huggingface.co/docs/transformers/model_doc/bert) — BertConfig và model(config) khởi tạo ngẫu nhiên, không tải checkpoint.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
