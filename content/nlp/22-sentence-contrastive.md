# Semantic similarity: bi-encoder và contrastive sentence embeddings

> NLP-22 · Retrieval · Ưu tiên B · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Input cặp câu hoặc query/document; output similarity hoặc retrieval ranking. Bi-encoder encode riêng, cache gallery; cross-encoder encode joint có tương tác sâu nhưng không cache pair representation. Không phải lấy CLS của model scratch bất kỳ đã có embedding semantic tốt.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | TF-IDF cosine | Khó paraphrase khác từ. | Train dense embeddings trên positive/negative pairs. |
| 2 | Bi-encoder contrastive | False negatives trong batch, hard examples khó. | Dedup, multi-positive loss hoặc hard negative mining. |
| 3 | Cross-encoder rerank | Tốn cost mỗi pair. | Retrieve top-K bằng sparse/dense rồi rerank. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Semantic similarity: bi-encoder và contrastive sentence embeddings](../../docs/assets/diagrams/nlp-22.svg)

Shared encoder f, maskedpool,L 2 normalize→u,v. Similarity matrixS_ij=u_i·v_j/τ; diagonal làpositive trong demo. InfoNCE CE trên mỗi hàng học phân biệt positive vớiin-batch negatives. Nếu haiqueries cùng relevantdocument, coi off-diagonal lànegative tạo supervision sai; cần mask hoặcmulti-positive objective. Temperature nhỏ làm distribution sắc và gradient khó nếu labels nhiễu.

## 4. Loss, decoding và metric

Contrastive CE/triplet hoặc regression STS theo annotation. Retrieval dùngRecall@K, MRR, nDCG; STS dùngSpearman/Pearson theo task. Embeddingcosine calibration không tương đương xác suất relevance. Đánh giá identity/group split nếu pairs tạo từ cùng câu.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/22-sentence-contrastive.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
import torch.nn.functional as F
encoder=nn.Linear(16,8)
x=torch.randn(5,16)
q=F.normalize(encoder(x),dim=-1)
d=F.normalize(encoder(x+.05*torch.randn_like(x)),dim=-1)
scores=q@d.T/.1
loss=F.cross_entropy(scores,torch.arange(5)); loss.backward()
assert scores.shape==(5,5)
print('toy recall@1',float((scores.argmax(1)==torch.arange(5)).float().mean()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Baseline TF-IDF; train encoder2–4layers từ đầu vớipairs được phép. So mean/CLS pooling, temperature và hard negatives vừa phải. Không dùng pre-trained sentence-transformers checkpoint khi đề cấm; paper SBERT giúp hiểu formulation, không chuyển nguyên điểm pretrained.

## 7. Chẩn đoán failure mode

Loss giảm nhưng retrieval kém:negatives quá dễ hoặc lexical shortcut. Collapse: cosine mọi câu≈1. False negatives từ duplicateanswer cần xử lý trước tăngbatch.

## 8. Tự kiểm tra trước khi chuyển bài

Tại sao cùng relevantdocument trong batch làm negative giả? Cross-encoder có cache được embedding chung cho mọi query không?

## 9. Nguồn gốc và tài liệu chính thức

- [Sentence-BERT](https://arxiv.org/abs/1908.10084) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [DPR](https://arxiv.org/abs/2004.04906) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-retrieval](../../projects/nlp-retrieval/README.md) và chạy [notebook từng bước](../../projects/nlp-retrieval/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
