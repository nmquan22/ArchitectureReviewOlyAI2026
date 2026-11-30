# Multi-label và mất cân bằng: sửa target trước khi sửa loss

> VISION-06 · Classification · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Single-label chọn đúng một trong C lớp; multi-label mỗi ảnh có vector nhị phân [C] với nhiều số1. Ví dụ ảnh vừa có khói vừa có lửa. Target float [B,C], không phải LongTensor [B]. Mất cân bằng có thể nằm giữa class, giữa positive/negative từng class hoặc giữa background/foreground.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Softmax cho ảnh nhiều nhãn | Các lớp bị ép cạnh tranh mặc dù cùng xuất hiện. | Dùng sigmoid độc lập và BCE. |
| 2 | BCE đều | Nhãn hiếm đóng góp ít; threshold0.5 có thể không hợp. | Thử pos_weight hoặc threshold từng lớp. |
| 3 | Reweight mạnh | Model dự đoán dư positive, calibration lệch. | Tune trên validation sạch và theo metric chính. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Multi-label và mất cân bằng: sửa target trước khi sửa loss](../../docs/assets/diagrams/vision-06.svg)

Head vẫn là Linear(D,C). BCEWithLogits gộp sigmoid và log loss ổn định số học. pos_weight[c]=negative_count/positive_count tăng phần positive của lớp c, không phải nhân đều toàn loss của class. Trong multiclass CE, weight[c] tác động theo nhãn thật và công thức reduction khác. Sampling cân bằng rồi đồng thời reweight cực mạnh có thể đếm bù hai lần. Focal loss giảm trọng số mẫu dễ; không phải thuốc chữa nhãn sai.

## 4. Loss, decoding và metric

Dùng BCE logits, inference sigmoid rồi threshold. Báo macro/micro-F1 và PR-AUC khi phù hợp; không đánh giá bằng accuracy tính cả hàng triệu true negative. Threshold chỉ tìm trên val/OOF, khóa trước test. Nếu positive count bằng0 trong train thì loss weighting không tạo ra thông tin mới.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/06-multilabel-imbalance.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
x = torch.randn(4,8)
y = torch.tensor([[1.,0.,1.],[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
pos = y.sum(0)
w = ((len(y)-pos)/pos.clamp_min(1)).clamp(max=5)
head = nn.Linear(8,3)
z = head(x)
loss = nn.BCEWithLogitsLoss(pos_weight=w)(z,y)
loss.backward()
pred = z.sigmoid() >= torch.tensor([.5,.4,.5])
assert pred.shape == y.shape
print('pos_weight',w.tolist(),'loss',float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Đầu tiên BCE không trọng số, sau đó sqrt hoặc clipped pos_weight để tránh nhãn hiếm nhiễu chi phối. So threshold chung với threshold per-class khi val đủ mẫu. Lưu raw logits để thử calibration và ensemble không cần train lại.

## 7. Chẩn đoán failure mode

Recall tăng mà F1 giảm: xem precision và threshold. NaN từ count0: clamp count nhưng vẫn báo lớp thiếu dữ liệu. Single-label sáu hành động robot dùng CE, không đổi sang BCE chỉ vì mất cân bằng.

## 8. Tự kiểm tra trước khi chuyển bài

pos_weight khác CE weight ở đâu? Vì sao accuracy cao vẫn có thể bỏ sót toàn bộ lớp hiếm?

## 9. Nguồn gốc và tài liệu chính thức

- [PyTorch BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html) — Định nghĩa pos_weight và yêu cầu target.
- [Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html) — Phân biệt averaging và precision/recall.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-multilabel](../../projects/cv-multilabel/README.md) và chạy [notebook từng bước](../../projects/cv-multilabel/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
