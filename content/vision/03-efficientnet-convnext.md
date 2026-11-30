# EfficientNet và ConvNeXt: dùng compute vào đâu?

> VISION-03 · Backbone · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Vẫn là x→class nhưng mục tiêu thực hành là tìm backbone tốt theo thời gian và VRAM. EfficientNet phối hợp depth, width, resolution; ConvNeXt hiện đại hóa CNN với depthwise convolution, kernel lớn và thiết kế block khác ResNet. Hai hướng không phải một chuỗi lịch sử thay thế bắt buộc.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Chỉ tăng resolution | Chi phí feature map tăng nhanh; có thể không giảm lỗi ngữ nghĩa. | Cân bằng resolution, width và depth. |
| 2 | EfficientNet MBConv + SE | Nhiều phép toán nhỏ có thể chậm trên GPU cụ thể. | Đo latency thực, thử CNN hiện đại như ConvNeXt. |
| 3 | ConvNeXt nhỏ | Mô hình lớn hơn dễ overfit khi scratch ít dữ liệu. | Chọn backbone theo learning curve, không theo bảng ImageNet. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc EfficientNet và ConvNeXt: dùng compute vào đâu?](../../docs/assets/diagrams/vision-03.svg)

MBConv thường expand channel bằng 1×1, depthwise k×k xử lý riêng từng channel, SE tạo trọng số channel rồi project về. Depthwise rẻ về FLOPs nhưng không đồng nghĩa nhanh nhất vì memory access. ConvNeXt block dùng depthwise kernel lớn, LayerNorm và pointwise MLP theo channel; inverted bottleneck tăng không gian biểu diễn. Khi dùng encoder đa scale, lấy output từng stage trước pooling, không lấy vector classifier rồi cố khôi phục pixel.

## 4. Loss, decoding và metric

CE cho single-label; cùng một backbone có thể dùng BCE khi multi-label. Báo accuracy hoặc macro-F1 cùng peak VRAM, images/s và tổng phút. Số tham số thấp không phản ánh đầy đủ tốc độ. Đổi model cần kiểm tra preprocessing của chính bạn vì weights=None không cung cấp lý do dùng normalize của checkpoint.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/03-efficientnet-convnext.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torchvision.models import efficientnet_b0, convnext_tiny
for builder in (efficientnet_b0,convnext_tiny):
    m = builder(weights=None,num_classes=3).eval()
    with torch.inference_mode():
        z = m(torch.randn(1,3,64,64))
    assert z.shape == (1,3)
    print(builder.__name__, sum(p.numel() for p in m.parameters()),tuple(z.shape))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

So ResNet18, EfficientNet-B0 và ConvNeXt-Tiny bằng cùng 15–20 phút đầu, giữ budget để train ứng viên tốt nhất. Nếu ảnh rất nhỏ, benchmark stem trước. Điểm xuất phát augment vừa phải; mixup mạnh cộng label smoothing mạnh có thể làm scratch underfit.

## 7. Chẩn đoán failure mode

Loss giảm chậm: thử giảm regularization trước khi kết luận kiến trúc yếu. GPU utilization thấp: benchmark DataLoader và kernel nhỏ. Đừng dùng from_pretrained hay weights=DEFAULT trong đề cấm checkpoint.

## 8. Tự kiểm tra trước khi chuyển bài

Vì sao model ít FLOPs có thể chạy chậm? Khi nào tăng resolution đáng hơn tăng số channel?

## 9. Nguồn gốc và tài liệu chính thức

- [EfficientNet](https://arxiv.org/abs/1905.11946) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [ConvNeXt](https://arxiv.org/abs/2201.03545) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-classification](../../projects/cv-classification/README.md) và chạy [notebook từng bước](../../projects/cv-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
