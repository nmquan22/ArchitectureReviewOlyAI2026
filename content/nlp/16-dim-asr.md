# DimABSA I — DimASR: aspect-conditioned valence–arousal regression

> NLP-16 · DimABSA · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Theo task chính thức, aspect/target được cho cho regression; dự đoán cặpVA liên tục. VA trong khoảng1…9, thường định dạng hai chữ số thập phân khi xuất. Valence là sắc thái tích cực/tiêu cực, arousal là mức kích hoạt/cường độ; không đồng nhất arousal cao với sentiment tích cực.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Một sentiment class | Positive không phân biệt intensity và arousal. | Hai regression outputs điều kiện theo aspect. |
| 2 | CLS chỉ toàn câu | Câu nhiều aspect có VA khác nhau. | Aspect span/pair representation. |
| 3 | Hai số không ràng buộc | Có thể vượt thang và bias class/domain. | Bounded head hoặc clip, chuẩn hóa targets và validation calibration. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc DimABSA I — DimASR: aspect-conditioned valence–arousal regression](../../docs/assets/diagrams/nlp-16.svg)

Encoder(text,aspect)→target representation→Linear(D,2). Có thể raw regression rồi clip1…9 lúc output, hoặc1+8·sigmoid(z) để bounded; bounded dễ saturation gần1/9. Normalize y′=(y−5)/4 giúp scale loss thuận tiện, rồi inverse transform. Không tự ép arousal=|valence−5|: hai chiều có tương quan nhưng không cùng một hàm. TrackA aspect và TrackB stance target có formulation liên quan nhưng domain khác.

## 4. Loss, decoding và metric

MSE là baseline khớp RMSE; SmoothL1 thử khi outliers/label disagreement. Báo RMSE theo official scorer, thêm RMSE từng chiều để diagnostic. Không trộn RMSE và mean per-dimension RMSE rồi xem giống nhau nếu evaluator gộp khác. Output formatting giữID và schema thật.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/nlp/16-dim-asr.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
features=torch.randn(4,32)
head=nn.Linear(32,2)
pred=1+8*head(features).sigmoid()
y=torch.tensor([[7.8,7.1],[2.5,6.7],[5.,4.8],[8.2,3.2]])
loss=nn.functional.mse_loss(pred,y); loss.backward()
rmse=loss.detach().sqrt()
assert ((pred>=1)&(pred<=9)).all()
print('pred',pred.detach().tolist(),'toy RMSE',float(rmse))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Baseline aspect mean/constant5, rồi target-aware encoder. So raw+clip và bounded head trong cùng setting. Tách errors theo extremeVA, implicit targets, domain/language. Ensemble trung bình VA và calibrate chỉ trên held-out/OOF.

## 7. Chẩn đoán failure mode

Valence ổn arousal kém: supervision arousal khó hoặc head đang dựa sentiment shortcut. RMSE tốt trên sentence duplicates có thể không tổng quát. Đừng dùng model sentiment categorical pretrained nếu đề cấm weights.

## 8. Tự kiểm tra trước khi chuyển bài

Một nhận xét tiêu cực có thể arousal cao không? Bounded sigmoid và raw+clip có tradeoff gradient gì?

## 9. Nguồn gốc và tài liệu chính thức

- [DimABSA: đặc tả chính thức](https://dimabsa.github.io/DimABSA2026/) — Nguồn chuẩn cho schema, thang VA và evaluator; dùng scorer của ban tổ chức khi chấm thật.
- [DimABSA task paper](https://aclanthology.org/2026.semeval-1.452/) — Task overview; đề xuất ở đây ưu tiên mô hình scratch nhỏ.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-regression](../../projects/nlp-regression/README.md) và chạy [notebook từng bước](../../projects/nlp-regression/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
