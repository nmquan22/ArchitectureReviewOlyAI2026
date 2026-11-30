# DimABSA III — DimASQP: thêm category và structured decoding

> NLP-18 · DimABSA · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Output(A,C,O,VA), category dạngENTITY#ATTRIBUTE nằm trong ontology cho phép. Không phải mọi tổ hợp entity/attribute đều hợp lệ. Explicit/implicit aspects và opinions phải theo schema data thật; không ép mọi tuple phải có span token nếu annotation dùngNULL.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | DimASTE + category sau cùng | Pair sai làm category sai; nhiều tuple có cấu trúc không hợp lệ. | Shared pair representation cho category và VA. |
| 2 | Flat category softmax | Không chia sẻ thông tin entity/attribute, lớp hiếm khó học. | Hierarchical/factorized heads nhưng constrain valid combinations. |
| 3 | Seq 2 seq structured output | Linh hoạt nhưng scratch dễ format lỗi/hallucinate span. | Span-copy hoặc constrained candidate decoder phù hợp budget. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc DimABSA III — DimASQP: thêm category và structured decoding](../../docs/assets/diagrams/nlp-18.svg)

Pair feature từ aspect/opinion có thể concat sentence context và target type. Head existence, category và VA cùng dùng representation. Factorized categorypredict entity vàattribute riêng; decode chỉ trong tậpvalid pairs để không tạoFOOD#thuộc tính không tồn tại. NếuNULL cần learnedNULL candidate, không lấyPAD state. Với generative output, substring constraints giữ case và text boundaries nhưng không tự giải link/VA; cần parser và valid syntax.

## 4. Loss, decoding và metric

L=Lextract+Llink+λcatCEcategory(positives)+λvaMSE(positives). Category accuracy trên gold pairs là diagnostic; metric cuối là official cF1 cho quadruplets. Formatting VA hai chữ số và ID không bù được semantic errors nhưng format sai có thể làm mất score hoàn toàn.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/18-dim-asqp.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
import torch.nn.functional as F
pair=torch.randn(4,32)
entity=nn.Linear(32,3)(pair); attr=nn.Linear(32,3)(pair)
# Chỉ 4 category hợp lệ: (entity, attribute).
valid=torch.tensor([[0,0],[0,2],[1,1],[2,0]])
score=entity[:,valid[:,0]]+attr[:,valid[:,1]]
va=1+8*nn.Linear(32,2)(pair).sigmoid()
loss=F.cross_entropy(score,torch.tensor([0,1,2,3]))
loss+=.1*F.mse_loss(va,torch.tensor([[7.,6.],[3.,8.],[5.,5.],[8.,4.]]))
loss.backward(); chosen=valid[score.argmax(-1)]
assert chosen.shape==(4,2)
print('valid category pairs',chosen.tolist())
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Giữ DimASTE backbone, thêm categoryhead trước. So flatcategory và hierarchy chỉ nếu class distribution hỗ trợ. Dùng official evaluator local trên output nhỏ thủ công và roundtrip parser. Giới hạn trial để không overfit val ontology labels hiếm.

## 7. Chẩn đoán failure mode

Quads bị nhân đôi: dedup tuple key đúng, không chỉ aspect. Một pair có nhiềucategory có thể cần multilabel tùy data; kiểm tra trước dùngsoftmax. Category đúng nhưng span case sai vẫn có thể bị chấm sai.

## 8. Tự kiểm tra trước khi chuyển bài

Factorized category heads có thể tạo invalid combination thế nào? Vì sao generative output phải có substring/copy constraints?

## 9. Nguồn gốc và tài liệu chính thức

- [DimABSA: đặc tả chính thức](https://dimabsa.github.io/DimABSA2026/) — Nguồn chuẩn cho schema, thang VA và evaluator; dùng scorer của ban tổ chức khi chấm thật.
- [DimABSA task paper](https://aclanthology.org/2026.semeval-1.452/) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-relation](../../projects/nlp-relation/README.md) và chạy [notebook từng bước](../../projects/nlp-relation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
