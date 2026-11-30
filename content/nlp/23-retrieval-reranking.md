# Retrieval → reranking: BM25, dense search và upper-bound recall

> NLP-23 · Retrieval · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Cho query, chọn tài liệu/đáp án liên quan trong corpus. Pipeline 2 stages: retrieveK ứng viên rẻ rồi rerank đắt. Nếu đáp án không nằm trong top-K, reranker dù hoàn hảo cũng không tìm lại được từ phần corpus đã bỏ.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | TF-IDF / BM25 | Lexical mismatch bỏ paraphrase. | Dense retrieval hoặc hybrid rank fusion. |
| 2 | Dense retrieval | Scratch ít pairs có thể thua BM25; tên riêng cần lexical. | Hybrid sparse+dense và rerank top-K. |
| 3 | Cross-encoder rerank | Cost theoK vàlength, có thể cắt passage chứa evidence. | ChọnK bằng recall/cost và windowing theo task. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Retrieval → reranking: BM25, dense search và upper-bound recall](../../docs/assets/diagrams/nlp-23.svg)

BM25 cân bằngTF saturation và documentlength; TF-IDF không giống hệt BM25. Reciprocal Rank Fusion dùng tổng1/(k+rank) để kết hợp ranking mà không đòi score calibration. Cross-encoder[q SEP doc]→relevance score học tương tác token. Hard negatives từretrieval thật làmtraining gầninference; random negatives dễ có thể cho val giả đẹp. Data split cần giữqueries/docs liên quan đúng theo kịch bản triển khai.

## 4. Loss, decoding và metric

Recall@K ởretrieve,MRR/nDCG@K hoặc accuracy ởrerank tùy task. BinaryBCE hoặc pairwise/listwise rankingloss. Báo tổnglatency gồm tokenize và encoding. Code dưới là TF-IDF retrieval; công thức BM25 được mô tả riêng.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/23-retrieval-reranking.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
corpus=['battery life lasts ten hours','screen brightness is low',
    'food contains toxic metal','fast clean delivery']
v=TfidfVectorizer(ngram_range=(1,2)); docs=v.fit_transform(corpus)
query=v.transform(['battery lasts hours'])
scores=cosine_similarity(query,docs)[0]
rank=scores.argsort()[::-1]
assert rank[0]==0
sparse=[0,1,2]; dense=[1,0,3]
rrf={i:sum(1/(60+r.index(i)+1) for r in (sparse,dense) if i in r)
    for i in set(sparse+dense)}
print('retrieved',rank.tolist(),'RRF',sorted(rrf,key=rrf.get,reverse=True))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Khởi đầu TF-IDF/BM25 trong vài phút, đo recall@5/20/50. Chỉ train reranker nếu oracle top-K recall đủ. Với tên riêng ASR sai, charn-gram lexical có thể bổ sung semantic encoder. Dành budget cho chunking và negatives.

## 7. Chẩn đoán failure mode

Rerankscore cao nhưng end-to-end thấp: retrieval miss. Document chunk trùng train/val: leakage. RRF k là hằngsố smoothingrank, không phải sốứngviênK; tránh nhầm.

## 8. Tự kiểm tra trước khi chuyển bài

Nếu Recall@20=0.7 thì reranker top1 có thể đạt0.9 trên cùng pool không? Tại sao hybrid hữu ích cho tên riêng?

## 9. Nguồn gốc và tài liệu chính thức

- [DPR](https://arxiv.org/abs/2004.04906) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [Text feature API](https://scikit-learn.org/stable/modules/feature_extraction.html) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-retrieval](../../projects/nlp-retrieval/README.md) và chạy [notebook từng bước](../../projects/nlp-retrieval/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
