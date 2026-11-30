# Định vị một vật: classification head + bbox head

> VISION-08 · Detection · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Giả sử mỗi ảnh có đúng một object cần tìm. Nhãn gồm class [B] và bbox [B,4]. Quy ước phải rõ: xyxy pixel hay cxcywh chuẩn hóa. Ví dụ code dùng xyxy chuẩn hóa. Nếu ảnh có nhiều object và lấy một box tùy ý, target mơ hồ sẽ gây lỗi mà head lớn hơn không sửa được.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Classifier ảnh | Biết vật gì nhưng không biết ở đâu. | Thêm regression head. |
| 2 | Một bbox toàn ảnh | Không biểu diễn được nhiều vật và ảnh không vật. | Chuyển dense detector hoặc proposal detector. |
| 3 | L1 / SmoothL1 bbox | Cùng sai số tọa độ nhưng IoU rất khác theo kích thước. | Kết hợp IoU loss và kiểm tra geometry. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Định vị một vật: classification head + bbox head](../../docs/assets/diagrams/vision-08.svg)

Một encoder dùng chung tạo feature [B,D], tách head class [B,C] và head box [B,4]. Để đảm bảo x2>x1, có thể dự đoán hai góc rồi sort mỗi chiều hoặc dự đoán center+positive size và chuyển đổi. Cần giữ phép chuyển đổi differentiable. Feature pooling rất thô có thể thiếu thông tin vị trí; coordinate channels hoặc spatial head tốt hơn khi yêu cầu localization chính xác. Single-object không cần RPN hay NMS.

## 4. Loss, decoding và metric

L = CE + λbox·SmoothL1 hoặc GIoU. Theo dõi accuracy class và IoU riêng; loss tổng giảm có thể chỉ do class dễ. Dùng IoU trên cùng hệ tọa độ sau khi undo resize/pad. Không so bbox normalized với bbox pixel.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/08-single-object-localization.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
from torchvision.ops import generalized_box_iou_loss
feat = torch.randn(2,16)
cls, box = nn.Linear(16,3), nn.Linear(16,4)
raw = box(feat).sigmoid().reshape(2,2,2)
lo = raw.min(dim=1).values
hi = raw.max(dim=1).values
pred = torch.cat([lo,hi],dim=-1)
gt = torch.tensor([[.1,.2,.7,.8],[.2,.1,.8,.9]])
loss = nn.functional.cross_entropy(cls(feat),torch.tensor([0,2]))
loss = loss + generalized_box_iou_loss(pred,gt,reduction='mean')
loss.backward()
assert (pred[:,2:] >= pred[:,:2]).all()
print(pred.detach().tolist(),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Overfit vài ảnh với visualize box prediction và box thật. Sau đó thử SmoothL1 so với L1+GIoU. Nếu lỗi chủ yếu nhiều object, đổi formulation sang detector ngay, không dùng thêm hidden layer để cố ép một output.

## 7. Chẩn đoán failure mode

Box đảo góc làm IoU loss lỗi. Flip ảnh phải flip box. Resize giữ tỉ lệ kèm pad phải cập nhật box theo cả scale lẫn offset. Label class0 là object hợp lệ ở bài này, nhưng Torchvision two-stage reserved0 cho background.

## 8. Tự kiểm tra trước khi chuyển bài

Tại sao một bbox head không giải được ảnh nhiều vật? Bbox [0,0,1,1] mang ý nghĩa khác nhau khi pixel và normalized như thế nào?

## 9. Nguồn gốc và tài liệu chính thức

- [GIoU API](https://docs.pytorch.org/vision/main/generated/torchvision.ops.generalized_box_iou_loss.html) — Yêu cầu xyxy hợp lệ và reduction.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-detection](../../projects/cv-detection/README.md) và chạy [notebook từng bước](../../projects/cv-detection/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
