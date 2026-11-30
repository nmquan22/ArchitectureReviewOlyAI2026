# One-stage anchor-based: RetinaNet và focal loss

> VISION-10 · Detection · Ưu tiên B · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Output dự đoán ở mọi vị trí feature và nhiều anchor mỗi vị trí. Target gốc vẫn là list box và class; bộ matcher của detector biến chúng thành positive, negative và ignore anchors. Phần lớn anchors là background, tạo mất cân bằng lớn hơn nhiều so với classification ảnh.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Dense CE | Hàng nghìn negative dễ chi phối gradient. | Focal loss giảm trọng số ví dụ đã đoán đúng. |
| 2 | RetinaNet + FPN | Kích thước anchor hoặc assignment không khớp dữ liệu. | Đo positive count và recall trước khi tune gamma. |
| 3 | Anchor-free | Bỏ thiết kế nhiều anchor nhưng vẫn cần assignment. | So FCOS để hiểu phần nào là anchor, phần nào là dense prediction. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc One-stage anchor-based: RetinaNet và focal loss](../../docs/assets/diagrams/vision-10.svg)

Mỗi level P3…P7 đưa qua classification subnet và bbox subnet. Nếu A anchors mỗi location và C object classes, logits có A×C channel, box regression A×4. Focal loss FL = −αt(1−pt)^γ log(pt): γ=0 trở về dạng weighted CE/BCE; γ tăng tập trung hơn vào mẫu khó. Với sigmoid head, các object class thường không có background logit riêng; tất cả object logits thấp thể hiện background. Library có thể giữ quy ước label0 reserved để tương thích, cần đọc target API.

## 4. Loss, decoding và metric

Classification focal + box regression. Inference decode anchor offsets, filter scores rồi NMS. Đánh giá AP theo size và class; nếu AP_small thấp nhưng AP_large tốt, gamma không phải thay đổi đầu tiên. Focal giảm mẫu dễ nhưng cũng có thể nhấn mạnh mislabeled samples.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/10-retinanet.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torchvision.models.detection import retinanet_resnet50_fpn
from torchvision.ops import sigmoid_focal_loss
# API khởi tạo detector; ví dụ rẻ minh họa chính phép focal loss.
m = retinanet_resnet50_fpn(weights=None,weights_backbone=None,num_classes=3,
    min_size=64,max_size=96)
z = torch.randn(8,3,requires_grad=True)
y = torch.zeros_like(z); y[0,1]=1
loss = sigmoid_focal_loss(z,y,alpha=.25,gamma=2,reduction='mean')
loss.backward()
assert torch.isfinite(z.grad).all()
print(type(m).__name__,float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Giữ mặc định matcher/loss khi baseline chưa ổn. So với Faster R-CNN cùng resolution và thời gian. Chỉ tune anchor scale khi thống kê bbox cho thấy mismatch rõ. Với dữ liệu ít, một detector nhỏ train đủ epoch có thể hiệu quả hơn backbone lớn.

## 7. Chẩn đoán failure mode

Không positive anchor: kiểm tra resize, bbox scale và matching. Prediction toàn background có thể do prior/learning warmup, label offset hoặc loss imbalance. Đếm positive trước khi đổi optimizer.

## 8. Tự kiểm tra trước khi chuyển bài

Focal loss giải quyết hiện tượng nào? Nếu positive anchor bằng0 thì focal có tự cứu được không?

## 9. Nguồn gốc và tài liệu chính thức

- [RetinaNet / Focal loss](https://arxiv.org/abs/1708.02002) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [Torchvision: model API](https://docs.pytorch.org/vision/main/models.html) — API khởi tạo model; weights=None. Với detection/segmentation cần tắt cả weights_backbone.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-detection](../../projects/cv-detection/README.md) và chạy [notebook từng bước](../../projects/cv-detection/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
