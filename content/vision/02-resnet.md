# Residual learning: từ CNN sâu tới ResNet

> VISION-02 · Backbone · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Đầu vào và nhãn giống phân loại ảnh. Điểm thay đổi là cách học feature, không phải đổi loss. ResNet18 có thể làm classifier hoặc bỏ fc để làm encoder cho detection/segmentation. Khi train từ đầu, mọi layer đều cần gradient và thống kê chuẩn hóa phải phù hợp batch thực tế.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Xếp nhiều Conv | Mạng sâu có thể có train loss tệ hơn mạng nông. | Tạo đường identity để giữ thông tin và gradient. |
| 2 | BasicBlock: x + F(x) | Số channel hoặc spatial size đổi thì không cộng trực tiếp được. | Dùng projection 1×1 với stride tương ứng. |
| 3 | ResNet18/34 | Thêm tầng chưa chắc hiệu quả trong 5 giờ. | So throughput và lỗi trước khi chuyển backbone lớn. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Residual learning: từ CNN sâu tới ResNet](../../docs/assets/diagrams/vision-02.svg)

Block học y = ReLU(x + F(x)). Gradient đi qua nhánh identity và nhánh residual; đây là hỗ trợ tối ưu, không phải cam kết gradient không bao giờ biến mất. Nếu x là [B,64,56,56] còn F(x) là [B,128,28,28], shortcut cần Conv1×1 stride2 để đổi shape. Stem 7×7 stride2 + maxpool chuẩn ImageNet có thể quá mạnh với ảnh 32×32; có thể đổi thành 3×3 stride1 và bỏ maxpool. BatchNorm dùng thống kê batch lúc train, running statistics lúc eval; batch nhỏ khiến hai chế độ lệch nhau.

## 4. Loss, decoding và metric

CE và macro-F1 như chương 1. Khi so kiến trúc, giữ cùng split, augment, thời lượng; báo cả số epoch vì model nhanh thấy dữ liệu nhiều hơn. Weight decay và learning rate cần tune trong phạm vi nhỏ, không mặc định cùng LR là so sánh công bằng tuyệt đối.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/02-resnet.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
from torchvision.models import resnet18
m = resnet18(weights=None, num_classes=5)
m.conv1 = nn.Conv2d(3,64,3,stride=1,padding=1,bias=False)
m.maxpool = nn.Identity()
x = torch.randn(2,3,32,32)
z = m(x)
loss = nn.CrossEntropyLoss()(z,torch.tensor([1,4]))
loss.backward()
assert z.shape == (2,5)
print(tuple(z.shape), float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

ResNet18 scratch là mốc tốt để luyện pipeline. So stem gốc với stem nhỏ trên ảnh có vật nhỏ. Sau đó mới thử ResNet34 nếu loss train còn underfit. Một model có validation tốt sớm thường đáng giữ làm thành viên ensemble dù cuối cùng có model mạnh hơn.

## 7. Chẩn đoán failure mode

Nếu eval tụt mạnh mà train mode tốt, kiểm tra BatchNorm, normalize, model.eval và augment ở val. Nếu skip có projection mà nhánh residual sai shape, in từng stage C2/C3/C4/C5. Đừng freeze backbone ngẫu nhiên rồi chỉ train head.

## 8. Tự kiểm tra trước khi chuyển bài

Residual connection khác concat của U-Net thế nào? Khi nào shortcut phải có projection?

## 9. Nguồn gốc và tài liệu chính thức

- [ResNet](https://arxiv.org/abs/1512.03385) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [Torchvision: model API](https://docs.pytorch.org/vision/main/models.html) — API khởi tạo model; weights=None. Với detection/segmentation cần tắt cả weights_backbone.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-classification](../../projects/cv-classification/README.md) và chạy [notebook từng bước](../../projects/cv-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
