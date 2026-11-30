# Tokenizer từ đầu: word → BPE/Unigram → byte/character

> NLP-02 · Representation · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Tokenizer biến string thành token IDs, kèm offsets/word mapping nếu cần extraction. Vocab và quy tắc normalization là một phần model cần save. BPE và Unigram là thuật toán tokenizer, không phải pretrained model; có thể train trên text được phép.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Word vocab | OOV nhiều, từ hiếm có embedding ít dữ liệu. | Subword chia từ thành đơn vị nhỏ dùng chung. |
| 2 | BPE/Unigram | Sequence dài hơn word và nhãn word cần alignment. | Giữ offsets; byte/char cho coverage hoặc cipher. |
| 3 | Byte-level coverage | Ít UNK không có nghĩa sequence hiệu quả hay semantics tốt. | Đo fertility, truncation và metric downstream. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Tokenizer từ đầu: word → BPE/Unigram → byte/character](../../docs/assets/diagrams/nlp-02.svg)

BPE bắt đầu đơn vị nhỏ rồi merge cặp thường gặp; Unigram chọn tokenization theo mô hình xác suất và prune vocabulary. Character giữ ký tự Unicode, byte-level phân rã byte nên thường có thể biểu diễn input rộng với alphabet đầy đủ. Từ bị split không phải lỗi nếu downstream biết gom lại. Special tokens phải được đăng ký atomic, không chỉ viết chuỗi “[ASP]” và hy vọng không bị tách. Normalization lowercase/accent removal có thể phá case-sensitive extraction hoặc tên riêng.

## 4. Loss, decoding và metric

Tokenizer không có supervised task loss ở bước fit BPE thông thường. Đo tỷ lệ UNK, tokens/word, length quantiles và tỷ lệ target/span bị truncate. Vocab lớn giảm sequence nhưng thêm embedding V×D và ít observation/token. Chọn vocab theo data và thời gian, không mặc định 30 k.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/02-tokenization.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
corpus=['battery life is good','screen is dim','battery is not good']
tok=Tokenizer(models.BPE(unk_token='[UNK]'))
tok.pre_tokenizer=pre_tokenizers.Whitespace()
tok.train_from_iterator(corpus,trainers.BpeTrainer(vocab_size=80,
    special_tokens=['[PAD]','[UNK]','[CLS]','[SEP]','[ASP]','[/ASP]']))
e=tok.encode('battery life is good')
assert len(e.ids)==len(e.offsets)
print(list(zip(e.tokens,e.offsets)))
print('vocab',tok.get_vocab_size())
```

## 6. Thử nghiệm trong ngân sách 5 giờ

So vocab 2 k/4k/8k và char trên sample train, sau đó chỉ train model cho 2 ứng viên. Với NER/DimABSA, lưu offset_mapping và unit test roundtrip từ span về string. Freeze tokenizer trước ablation architecture để tránh confound.

## 7. Chẩn đoán failure mode

UNK0 nhưng score kém: chuỗi quá dài, truncate hoặc segmentation không ổn cho task. Character offsets Unicode phải dùng đúng convention codepoint/byte; không trộn hai loại. Vocab khác checkpoint tạo mapping sai dù vocab size trùng.

## 8. Tự kiểm tra trước khi chuyển bài

BPE vocab lớn đánh đổi cái gì? Vì sao không có UNK chưa đủ kết luận tokenizer tốt?

## 9. Nguồn gốc và tài liệu chính thức

- [Tokenizers quicktour](https://huggingface.co/docs/tokenizers/quicktour) — Train tokenizer từ iterator và offsets.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
