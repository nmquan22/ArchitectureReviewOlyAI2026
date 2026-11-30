# Text classification: TF-IDF → linear model → neural encoder

> NLP-01 · Classification · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Input một văn bản, output một class, như tác giả, hazard category hoặc sentiment. Trước tokenizer neural, cần baseline CPU mạnh để kiểm tra signal và split. Author classification đặc biệt dễ rò rỉ chủ đề, dấu tên và văn bản trùng.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Majority class | Không sử dụng văn bản, chỉ đo độ khó nền. | TF-IDF word/character n-gram khai thác từ và phong cách. |
| 2 | TF-IDF + linear | Không hiểu thứ tự dài và paraphrase. | TextCNN/BiLSTM/Transformer khi lỗi cần composition. |
| 3 | Neural encoder | Có thể kém TF-IDF trong data nhỏ, scratch. | Giữ sparse model làm baseline hoặc ensemble có validation. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Text classification: TF-IDF → linear model → neural encoder](../../docs/assets/diagrams/nlp-01.svg)

TF(t,d) đo xuất hiện trong document; IDF giảm từ phổ biến. Word n-gram giữ mẫu ngắn, char n-gram chống typo và học hình thái/phong cách. Vector sparse[V] đưa qua logistic regression hoặc LinearSVC. Fit vocabulary và IDF trên train fold; transform val bằng đúng vectorizer đó. Nếu dùng test unlabeled để fit vocab, đó là transductive preprocessing cần được đề cho phép và ghi rõ, không âm thầm làm mặc định.

## 4. Loss, decoding và metric

Logistic regression tối ưu log loss; SVM margin loss. Macro-F1 nếu lớp hiếm, accuracy nếu metric đề như vậy. LinearSVC không có probability trực tiếp; không softmax decision_function rồi xem đó là calibrated probs. Duplicate removal phải diễn ra trước split/grouping.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/01-tfidf-linear.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
texts=['fresh salad safe','clean water safe','toxic metal detected',
    'poison in food','safe clean meal','metal contamination toxic']
y=[0,0,1,1,0,1]
m=make_pipeline(TfidfVectorizer(analyzer='char',ngram_range=(3,5)),
    LogisticRegression(max_iter=300))
m.fit(texts,y)
p=m.predict_proba(['toxic contamination','fresh clean meal'])
assert p.shape==(2,2)
print(p.tolist())
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Trong 30 phút đầu thử word1–2gram và char3–5gram, min_df theo quy mô train. Xem top features, confusion và ví dụ sai. Nếu neural chỉ hơn public LB mà thua val sạch, chưa có lý do bỏ sparse baseline.

## 7. Chẩn đoán failure mode

Score quá đẹp: text gần trùng, split cùng nguồn/template hoặc ID leak. Char model có thể học HTML tag/source marker. Remove đặc trưng rò rỉ dựa hiểu data, không vì muốn làm baseline yếu đi.

## 8. Tự kiểm tra trước khi chuyển bài

Vì sao char n-gram có thể mạnh cho tác giả? Nếu vectorizer fit cả val thì điều gì đã được nhìn trước?

## 9. Nguồn gốc và tài liệu chính thức

- [Scikit-learn text features](https://scikit-learn.org/stable/modules/feature_extraction.html) — TF-IDF, n-grams và sparse feature pipeline.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-tfidf](../../projects/nlp-tfidf/README.md) và chạy [notebook từng bước](../../projects/nlp-tfidf/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
