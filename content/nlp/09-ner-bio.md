# NER: BIO/BIOES, subword alignment và entity F1

> NLP-09 · Extraction · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

NER flat gán entity span có type. BIO dùng B-TYPE đầu entity, I-TYPE phần tiếp, O ngoài entity; BIOES thêm end và singleton. Annotation có thể word-level hoặc character offsets, cần map vào tokenization của model rồi map về đơn vị metric.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Dictionary / token classifier | Tên mới và context mơ hồ khó; output BIO có thể sai cấu trúc. | Context encoder + token head. |
| 2 | Encoder + Linear BIO | Softmax độc lập không ràng buộc transitions. | CRF hoặc decoding constraints khi lỗi invalid tags đáng kể. |
| 3 | Flat BIO | Không biểu diễn nested/overlap entities. | Span classification hoặc pointer formulation. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc NER: BIO/BIOES, subword alignment và entity F1](../../docs/assets/diagrams/nlp-09.svg)

Encoder hidden[B,L,D]→Linear[B,L,T]. Một word bị BPE tách 3 pieces: cách1 chỉ supervise first piece, các piece khác−100; cách2 lặp nhãn và đổi B→I ở pieces sau. Hai cách khác về loss weighting: từ dài đóng góp nhiều hơn ở cách2. Khi metric word-level, gom pieces trước decode entity. Special tokens/PAD nhận−100 cho CE. Không chỉ đếm token đúng vìO thường chiếm đa số.

## 4. Loss, decoding và metric

CrossEntropyLoss(ignore_index=−100), metric entity-level exact span+type F1 theo evaluator. BIOES không tự tăng điểm nếu mapping sai. Nếu char offsets, end thường exclusive nhưng phải đọc schema; giữ original text để extract case và whitespace đúng.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/09-ner-bio.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from transformers import BertConfig,BertForTokenClassification
cfg=BertConfig(vocab_size=40,hidden_size=32,num_hidden_layers=1,
    num_attention_heads=4,intermediate_size=64,num_labels=5)
m=BertForTokenClassification(cfg)
ids=torch.tensor([[2,5,6,7,3,0]])
# CLS, word1-first, word1-continuation, word2, SEP, PAD
labels=torch.tensor([[-100,1,-100,0,-100,-100]])
out=m(input_ids=ids,attention_mask=ids.ne(0),labels=labels)
out.loss.backward(); assert out.logits.shape==(1,6,5)
print(float(out.loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Baseline encoder nhỏ+Linear, train from scratch, first-piece labeling để dễ debug. In bảng word/subwords/labels 10 sample. So CRF chỉ sau alignment được kiểm tra. Đánh giá entity length, rare type và OOV/name mới.

## 7. Chẩn đoán failure mode

Token accuracy95% mà entity F1 thấp:O dominance hoặc boundary sai. Entity bị nhân đôi khi word split: gom subwords sai. Không lower-case output khi scorer case-sensitive.

## 8. Tự kiểm tra trước khi chuyển bài

First-piece-only và label-all-pieces khác nhau về weighting ra sao? BIO có biểu diễn entity lồng nhau được không?

## 9. Nguồn gốc và tài liệu chính thức

- [Token classification guide](https://huggingface.co/docs/transformers/tasks/token_classification) — Align word/subword, mask special tokens bằng −100.
- [BiLSTM-CRF](https://arxiv.org/abs/1508.01991) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-tagging](../../projects/nlp-tagging/README.md) và chạy [notebook từng bước](../../projects/nlp-tagging/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
