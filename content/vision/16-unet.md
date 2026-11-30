# U-Net: giữ ngữ cảnh sâu và chi tiết nông

> VISION-16 · Segmentation · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Giống semantic segmentation. Backbone bất kỳ trả các feature đa resolution; decoder upsample và ghép feature từ encoder. U-Net là kiến trúc rất hay dùng cho semantic, nhưng có thể đổi target/head để dự đoán boundary, distance hoặc embedding phục vụ instance.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | FCN chỉ upsample tầng cuối | Feature sâu thiếu biên và vị trí chính xác. | Skip concat feature nông vào decoder. |
| 2 | U-Net encoder nhỏ | Có thể thiếu receptive field hoặc feature mạnh. | Dùng ResNet/ConvNeXt encoder từ đầu nếu budget cho phép. |
| 3 | U-Net lớn | VRAM tăng, dễ overfit, không tự sửa merge instance. | Tối ưu target/loss/crop trước khi tăng encoder. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc U-Net: giữ ngữ cảnh sâu và chi tiết nông](../../docs/assets/diagrams/vision-16.svg)

Encoder C1…C5 giảm resolution; decoder D4=Conv(concat(upsample(C5),C4)), rồi lặp tới độ phân giải cao. Concat tăng channel, khác residual add giữ channel. Encoder học ngữ cảnh “cái gì”, skip giúp biên “ở đâu”; skip vẫn là feature được học, không đảm bảo biên luôn chính xác. Trong SMP, encoder_weights=None tắt pretrained. classes=1 với activation=None cho binary logits; gọi sigmoid khi cần xác suất.

## 4. Loss, decoding và metric

L = BCEWithLogits + Dice như điểm khởi đầu; Dice soft tính theo sample/class có smoothing. Ảnh hoàn toàn rỗng cần quy tắc metric rõ; không để numerator/denominator0. Dice trên crop và Dice full image có thể khác vì sampling bias.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/16-unet.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
import segmentation_models_pytorch as smp
m=smp.Unet(encoder_name='resnet18',encoder_weights=None,
    in_channels=3,classes=1,activation=None)
x=torch.randn(2,3,64,64); y=(torch.rand(2,1,64,64)>.8).float()
z=m(x)
loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y)
loss=loss+smp.losses.DiceLoss(mode='binary',from_logits=True)(z,y)
loss.backward()
assert z.shape==y.shape
print(tuple(z.shape),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Bắt đầu ResNet18+U-Net crop256/512, giữ thời gian cho val full-frame. So crop ngẫu nhiên với có tỉ lệ positive crop; tránh chỉ train positive. Tăng resolution trước nếu foreground mảnh mất ở downsampling; đổi ConvNeXt chỉ sau khi baseline data/loss ổn.

## 7. Chẩn đoán failure mode

Aug mạnh hơn làm kém: kiểm tra crop xóa foreground, warp phá cấu trúc và train/val mismatch. Nếu Dice tăng mà số instance giảm, model đang nối các vật. Kiểm tra output logits trước threshold, không chỉ ảnh nhị phân.

## 8. Tự kiểm tra trước khi chuyển bài

Concat skip làm channel đổi như thế nào? Muốn dùng U-Net cho instance thì phải thay gì ngoài tên model?

## 9. Nguồn gốc và tài liệu chính thức

- [U-Net](https://arxiv.org/abs/1505.04597) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [SMP chính thức](https://github.com/qubvel-org/segmentation_models.pytorch) — API encoder_weights=None, logits và loss.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-segmentation](../../projects/cv-segmentation/README.md) và chạy [notebook từng bước](../../projects/cv-segmentation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
