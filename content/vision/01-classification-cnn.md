# Phân loại ảnh: CNN nhỏ, receptive field và pooling

> VISION-01 · Backbone · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Mỗi ảnh có đúng một lớp: x có shape [B,3,H,W], y là LongTensor [B], nhận giá trị 0…C−1. Ví dụ ảnh lá bệnh: toàn ảnh có thể chứa nhiều đốm nhưng label vẫn là bệnh của ảnh. Chia theo cây, bệnh nhân hoặc nguồn chụp khi nhiều ảnh có liên hệ. Không dùng random split để đánh giá khả năng tổng quát sang nguồn mới.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Flatten + Linear | Số tham số tăng theo kích thước ảnh; không khai thác tính cục bộ. | Conv dùng chung kernel để phát hiện mẫu ở nhiều vị trí. |
| 2 | CNN + pooling | Downsample quá sớm làm mất đốm nhỏ; mạng sâu khó tối ưu. | Giữ resolution giai đoạn đầu rồi thêm residual block. |
| 3 | CNN + global average pooling | Không biết vị trí nào gây quyết định; dễ học nền. | Kiểm tra crop và heatmap trước khi tăng backbone. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Phân loại ảnh: CNN nhỏ, receptive field và pooling](../../docs/assets/diagrams/vision-01.svg)

Conv3×3 biến [B,3,64,64] thành [B,32,64,64]; pooling giảm còn 32×32. Hai tầng sau ghép mẫu cục bộ thành dấu hiệu bệnh. Global average pooling gom từng channel thành một số: [B,D,H′,W′] → [B,D]. Linear cuối trả logits [B,C]. Pooling giúp xử lý nhiều kích thước ảnh nhưng có thể làm loãng một tổn thương cực nhỏ. Receptive field lý thuyết của chuỗi kernel tăng qua từng lớp; tăng độ sâu không đảm bảo mạng thực sự dùng hết ngữ cảnh đó.

## 4. Loss, decoding và metric

Dùng CrossEntropyLoss trực tiếp trên logits; không softmax trước loss. Accuracy phù hợp khi lớp gần cân bằng, macro-F1 cần thiết khi lớp hiếm quan trọng. Theo dõi confusion matrix và accuracy theo nguồn chụp. CE thấp nhưng val kém thường là overfit hoặc split khác phân phối, không tự động là thiếu độ sâu.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/01-classification-cnn.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
torch.manual_seed(42)
m = nn.Sequential(nn.Conv2d(3,32,3,padding=1), nn.ReLU(),
    nn.MaxPool2d(2), nn.Conv2d(32,64,3,padding=1), nn.ReLU(),
    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64,4))
x, y = torch.randn(2,3,64,64), torch.tensor([0,3])
logits = m(x)
loss = nn.CrossEntropyLoss()(logits,y)
loss.backward()
assert logits.shape == (2,4) and torch.isfinite(loss)
print('logits', tuple(logits.shape), 'loss', loss.item())
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Bắt đầu input 128 hoặc 224, CNN nhỏ, AdamW khoảng 1e−3 như điểm xuất phát. Trước hết overfit 32 ảnh, sau đó chạy full split ngắn. Thử duy nhất việc giảm stride đầu nếu lỗi tập trung ở đốm nhỏ. So sánh số ảnh/giây và val theo phút, rồi mới thay ResNet18.

## 7. Chẩn đoán failure mode

Nếu loss không giảm: in min/max của y, độ lệch chuẩn pixel và gradient của head. Nếu train quá tốt còn val thấp: xem ảnh trùng, nền hoặc label noise. Crop phải giữ đủ phần mang nhãn; random crop có thể biến ảnh bệnh thành crop lành mà vẫn giữ label bệnh.

## 8. Tự kiểm tra trước khi chuyển bài

Vì sao một ảnh có nhiều đốm không biến bài này thành multi-label? Khi nào pooling toàn ảnh làm mất tín hiệu quan trọng?

## 9. Nguồn gốc và tài liệu chính thức

- [Torchvision: model API](https://docs.pytorch.org/vision/main/models.html) — API khởi tạo model; weights=None. Với detection/segmentation cần tắt cả weights_backbone.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-classification](../../projects/cv-classification/README.md) và chạy [notebook từng bước](../../projects/cv-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
