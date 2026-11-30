# Sentence pair: NLI, paraphrase và input boundaries

> NLP-08 · Task heads · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Input gồm hai văn bản: premise/hypothesis, question/context hoặc text/aspect. Output là nhãn quan hệ hoặc score. Nối hai string không separator vẫn có thể học, nhưng model khó phân biệt vai trò và boundary, đặc biệt scratch.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Encode riêng + concat pooled | Hai câu không tương tác ở token level. | Cross-encoder với [CLS] A [SEP] B [SEP]. |
| 2 | Cross-encoder | Chi phí chạy lại cho mọi pair. | Bi-encoder retrieval rồi cross-encoder rerank. |
| 3 | Boundary/segment markers | Markers không mang ý nghĩa nếu không học và không atomic. | Đăng ký special tokens, giữ schema nhất quán. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Sentence pair: NLI, paraphrase và input boundaries](../../docs/assets/diagrams/nlp-08.svg)

BERT input pair gồm token_type_ids0 cho phầnA và1 cho phầnB, cộng vào embedding; separator là embedding token được học. Encoder bidirectional cho token hai phần attention lẫn nhau. RoBERTa-style có thể không dùng meaningful segment embedding nên không suy rộng mọi model có token_type_ids. Pair order có ý nghĩa ở entailment, không nhất thiết ở paraphrase. Nếu tự thêm tokens sau khởi tạo, resize token embeddings và đảm bảo tokenizer IDs được save.

## 4. Loss, decoding và metric

CE cho entailment/neutral/contradiction; BCE/regression nếu task định nghĩa như vậy. Đánh giá theo lexical overlap, negation và length. Pair split theo source/group khi cùng premise xuất hiện nhiều hypothesis để tránh signal trùng.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/08-sentence-pair-nli.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from transformers import BertConfig,BertForSequenceClassification
cfg=BertConfig(vocab_size=80,hidden_size=32,num_hidden_layers=1,
    num_attention_heads=4,intermediate_size=64,num_labels=3)
m=BertForSequenceClassification(cfg)
# 2=CLS,3=SEP; A rồi B. Các ID chỉ là ví dụ tổng hợp.
ids=torch.tensor([[2,5,6,3,7,8,3]])
segments=torch.tensor([[0,0,0,0,1,1,1]])
out=m(input_ids=ids,token_type_ids=segments,
    attention_mask=torch.ones_like(ids),labels=torch.tensor([2]))
out.loss.backward(); assert out.logits.shape==(1,3)
print(float(out.loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

So plain concatenation và registered separators như một ablation, không hứa marker luôn tăng điểm. Có thể thử target-aware segment/spans trước encoder lớn. Chọn truncation policy giữ câu hỏi/aspect đầy đủ, cắt context hợp lý.

## 7. Chẩn đoán failure mode

Model chỉ nhìn hypothesis: dataset shortcut. Special marker bị BPE tách thành nhiều token: token không được đăng ký. Max length cắt hết phầnB: tokenizer strategy hoặc nối input sai.

## 8. Tự kiểm tra trước khi chuyển bài

Separator và segment embedding có giống nhau không? Vì sao NLI không được tùy ý đổi thứ tự hai câu?

## 9. Nguồn gốc và tài liệu chính thức

- [Transformers: BERT API](https://huggingface.co/docs/transformers/model_doc/bert) — BertConfig và model(config) khởi tạo ngẫu nhiên, không tải checkpoint.
- [BERT paper](https://arxiv.org/abs/1810.04805) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
