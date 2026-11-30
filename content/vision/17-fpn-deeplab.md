# FPN decoder và DeepLab: giải quyết thiếu ngữ cảnh đa scale

> VISION-17 · Segmentation · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Target semantic không đổi. FPN tổng hợp feature đa scale; DeepLab dùng atrous/dilated convolution và ASPP để nhìn nhiều receptive field. Đây là hai hướng thiết kế, có thể so song song với U-Net, không mặc định DeepLab là bản nâng cấp thắng U-Net.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | U-Net skip concat | Decoder rộng tiêu tốn memory, ngữ cảnh có thể chưa đủ. | FPN dùng lateral/top-down hoặc ASPP thu ngữ cảnh nhiều dilation. |
| 2 | FPN | Scale weights và high-resolution fusion có thể chưa hợp vật mảnh. | Kiểm tra stride thấp, deep supervision hoặc thay decoder. |
| 3 | DeepLab/ASPP | Dilation không tạo chi tiết bị mất, có thể có gridding. | Giữ feature biên và chọn output stride theo vật thể. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc FPN decoder và DeepLab: giải quyết thiếu ngữ cảnh đa scale](../../docs/assets/diagrams/vision-17.svg)

Atrous conv chèn khoảng cách giữa các điểm kernel; tăng receptive field mà không nhất thiết giảm spatial resolution. ASPP chạy nhánh1×1, các nhánh3×3 dilation khác nhau và global context rồi fuse. FPN tạo feature pyramid bằng cộng lateral và top-down; decoder segmentation fuse các pyramid maps về cùng resolution. Model classifier tốt không đảm bảo decoder tốt: spatial stride và skip mới quyết định bao nhiêu chi tiết còn lại. Torchvision DeepLab có weights_backbone mặc định pretrained, cần đặt None.

## 4. Loss, decoding và metric

Giữ BCE+Dice hoặc CE để so decoder riêng. Ghi Dice/IoU theo object size và số connected components để phát hiện tăng mượt nhưng nối vật. Không chọn decoder chỉ vì val loss thấp nếu metric chính là PQ.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/17-fpn-deeplab.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
import segmentation_models_pytorch as smp
m=smp.FPN(encoder_name='resnet18',encoder_weights=None,
    classes=1,activation=None,decoder_pyramid_channels=64,
    decoder_segmentation_channels=32)
z=m(torch.randn(2,3,64,64))
y=torch.zeros_like(z); y[:,:,20:40,20:40]=1
loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y)
loss.backward()
assert z.shape==(2,1,64,64)
print(tuple(z.shape),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Ablation U-Net ResNet18 vs FPN ResNet18 cùng crop/loss. Sau đó thử DeepLab output stride và dilation. Không thay cả encoder lẫn decoder trong một so sánh nếu mục tiêu hiểu động cơ. Có thể ensemble probability maps khi coordinate đã khớp.

## 7. Chẩn đoán failure mode

Batch1 với ASPP global pooling+BN có thể lỗi training; dùng batch≥2 hoặc normalization thích hợp. Viền lưới: dilation/upsample. VRAM lớn: output stride thấp và ASPP nhiều channel.

## 8. Tự kiểm tra trước khi chuyển bài

ASPP tăng receptive field bằng cách nào? Vì sao dilation không thay thế skip cho biên?

## 9. Nguồn gốc và tài liệu chính thức

- [SMP chính thức](https://github.com/qubvel-org/segmentation_models.pytorch) — Khởi tạo encoder_weights=None và xuất raw logits.
- [DeepLabV3](https://arxiv.org/abs/1706.05587) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [FPN](https://arxiv.org/abs/1612.03144) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-segmentation](../../projects/cv-segmentation/README.md) và chạy [notebook từng bước](../../projects/cv-segmentation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
