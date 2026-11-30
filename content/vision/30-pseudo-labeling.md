# Semi-supervised: pseudo-label, OOF teacher và consistency

> VISION-30 · Learning strategy · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Labeled set L và unlabeled set U. Pseudo-label là dự đoán model được dùng làm supervision, không phải nhãn thật. Nếu tạo dự đoán cho validation bằng teacher đã thấy label của validation, đánh giá downstream bị leakage. Train-only self-distillation không tự tạo đánh giá OOF.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Train L | Ít nhãn, bỏ U. | Teacher dự đoán U rồi train student. |
| 2 | Hard pseudo-label mọi mẫu | Lỗi tự củng cố, lớp hiếm bị áp đảo. | Confidence filtering, soft targets và loss weight. |
| 3 | K-fold pseudo labels | Tốn compute, dễ dùng sai fold. | Chỉ train teacher trên folds khác, giữ val ngoài toàn pipeline. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Semi-supervised: pseudo-label, OOF teacher và consistency](../../docs/assets/diagrams/vision-30.svg)

Teacher eval dự đoán weak view, student train trên strong view tương thích label. Với segmentation, geometric augment phải biến đổi pseudo mask cùng ảnh. Soft target dùng distribution, giữ uncertainty; hard target argmax mất thông tin. Confidence cao không chắc đúng nếu domain shift. K-fold trên labeled data có thể tạo OOF soft predictions để distill; với U có thể ensemble teachers. Final val cần độc lập cả pseudo-label generation và quyết định chọn hyperparameters.

## 4. Loss, decoding và metric

L = Lsupervised + λu·mask(conf≥τ)·Lunsup, chuẩn hóa theo số mẫu hợp lệ. Mask rỗng trả zero hợp lệ có gradient; tránh mean empty NaN. Báo coverage theo class và precision pseudo trên held-out có nhãn. Không báo kết quả score giả từ synthetic demo.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/30-pseudo-labeling.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
import torch.nn.functional as F
student=torch.nn.Linear(8,3)
with torch.no_grad():
    probs=torch.randn(6,3).softmax(-1)
    conf,pseudo=probs.max(-1); keep=conf>.6
logits=student(torch.randn(6,8))
per=F.cross_entropy(logits,pseudo,reduction='none')
loss=(per*keep).sum()/keep.sum().clamp_min(1)
loss.backward()
assert torch.isfinite(loss)
print('coverage',keep.float().mean().item(),'loss',float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Baseline teacher scratch; thử soft target và ngưỡng trên val. Khởi đầu λu nhỏ, theo dõi label distribution. Trong5h so ít teachers tốt với nhiều folds thiếu thời gian. Giữ checkpoint supervised để fallback khi pseudo-label làm giảm điểm.

## 7. Chẩn đoán failure mode

Student kém: teacher sai nhưng tự tin, augmentation đổi nhãn, U khác domain hoặc weight quá cao. Coverage chỉ tập trung một class: per-class threshold hoặc balanced sampling phải được thử trên val, không mặc định giúp.

## 8. Tự kiểm tra trước khi chuyển bài

OOF predictions khác teacher prediction trên chính train của nó thế nào? Nếu không mẫu nào vượt confidence thì code loss cần làm gì?

## 9. Nguồn gốc và tài liệu chính thức

- [FixMatch](https://arxiv.org/abs/2001.07685) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [BYOL](https://arxiv.org/abs/2006.07733) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ssl](../../projects/cv-ssl/README.md) và chạy [notebook từng bước](../../projects/cv-ssl/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
