# DimABSA II — DimASTE: trích cặp aspect–opinion rồi hồi quy VA

> NLP-17 · DimABSA · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Output tập(A,O,VA): model phải tìm đúng hai spans, liên kết đúng và dự đoán đúng 2 số. DimASR chỉ được aspect cho sẵn, còn ở đây extraction là một phần nhiệm vụ. Chuỗi output giữ case gốc theo đặc tả; schema JSONL cần đọc đúng version data.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Dự đoán VA toàn câu | Không biết target và không xuất được nhiều tuple. | Extract aspect/opinion rồi pair VA head. |
| 2 | Pipeline BIO→pair→VA | Boundary/link errors lan truyền, VA tốt không cứu tuple sai. | Shared encoder, joint loss và candidate pair representation. |
| 3 | Joint pair VA | Nhiều negative pairs không có VA hợp lệ. | Tách relation existence và masked regression trên positive pairs. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc DimABSA II — DimASTE: trích cặp aspect–opinion rồi hồi quy VA](../../docs/assets/diagrams/nlp-17.svg)

Một thiết kế scratch: shared encoder→aspect BIO/span head + opinion BIO/span head; enumerate pair candidates; pair existence sigmoid và VA regression trên[eA,eO,context]. Với negative pairs, train existence0 nhưng không regression VA về0 vì 0 nằm ngoài thang và không có ý nghĩa. Training dùng gold candidates để học ban đầu nhưng evaluation phải predicted candidates. Có thể thêm predicted/perturbed boundaries để giảm train-inference gap, kiểm tra thay vì mặc định cải thiện.

## 4. Loss, decoding và metric

L=Lextract+λlinkLexist+λVALVA(positive only). Official cF1 đánh giá kết hợp extraction và VA; dùng script organizer, không tự thay bằngF 1 ×(1−RMSE/8). Báo extraction-only pairF1 và VA RMSE trên gold pairs như diagnostic riêng, ghi rõ oracle setting.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/17-dim-aste.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
import torch.nn.functional as F
pair=torch.randn(6,48)
exists=nn.Linear(48,1)(pair).squeeze(-1)
va=1+8*nn.Linear(48,2)(pair).sigmoid()
ylink=torch.tensor([1.,0.,0.,1.,0.,1.])
yva=torch.tensor([[7.,6.],[5.,5.],[5.,5.],[2.,8.],[5.,5.],[6.,4.]])
mask=ylink.bool(); per=(va-yva).square().mean(-1)
reg=(per*mask).sum()/mask.sum().clamp_min(1)
loss=F.binary_cross_entropy_with_logits(exists,ylink)+.1*reg
loss.backward(); assert va.shape==(6,2)
print(float(loss.detach()),'positive pairs',int(mask.sum()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Bước 1 gold spans→VA để hiểu regression; bước 2 predicted spans→VA để biết lỗi extraction; bước 3 joint. Tập trung candidate recall và linking trước encoder lớn. Trong 5 h, pair head nhỏ thường review/debug dễ hơn decoder sinh toàn JSON.

## 7. Chẩn đoán failure mode

MSE giảm nhưng cF1 không tăng: extraction/formatting hoặc threshold. Không pair nào được xuất: threshold hoặc label imbalance. Positive pair mask rỗng phải loss 0 hợp lệ, tránhmean empty.

## 8. Tự kiểm tra trước khi chuyển bài

Vì sao negative pair không nên bị regression VA về0? Làm sao phân biệt bottleneck extraction và regression?

## 9. Nguồn gốc và tài liệu chính thức

- [DimABSA: đặc tả chính thức](https://dimabsa.github.io/DimABSA2026/) — Nguồn chuẩn cho schema, thang VA và evaluator; dùng scorer của ban tổ chức khi chấm thật.
- [Span-level ASTE](https://aclanthology.org/2021.acl-long.367/) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-relation](../../projects/nlp-relation/README.md) và chạy [notebook từng bước](../../projects/nlp-relation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
