# Semantic segmentation: từ classification tới FCN

> VISION-15 · Segmentation · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Mỗi pixel mang class ID, không có instance ID. Input[B,3,H,W], multiclass target Long[B,H,W], logits[B,C,H,W]. Hai tế bào cùng class chạm nhau vẫn cùng giá trị semantic. Background là class hợp lệ; pixel không biết nhãn dùng ignore_index riêng.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Sliding window classifier | Tính feature lặp và output chậm từng patch. | Fully convolutional head tạo bản đồ dense một lần. |
| 2 | FCN coarse upsample | Pooling làm mất biên và vật nhỏ. | Skip features ở độ phân giải cao. |
| 3 | Semantic logits tốt | Không tách vật cùng class chạm nhau. | Instance formulation hoặc postprocess có giả định rõ. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Semantic segmentation: từ classification tới FCN](../../docs/assets/diagrams/vision-15.svg)

Thay linear classifier sau flatten bằng Conv1×1 trên feature map: mỗi location có C logits. Upsample logits về H,W rồi so mask. Conv1×1 chỉ trộn channel tại một vị trí, không tự phục hồi chi tiết đã mất vì downsample. Interpolation logits dùng bilinear; target class mask phải nearest-neighbor để không sinh ID lẻ. Binary có thể dùng1 channel+BCE hoặc2 channel+CE, cần nhất quán target và decoding.

## 4. Loss, decoding và metric

Multiclass dùng CE, ignore_index255 nếu data quy định như vậy. Binary dùng BCEWithLogits + Dice là baseline thường thực dụng. mIoU/Dice tính theo quy tắc class và background của đề; pixel accuracy có thể rất cao khi foreground hiếm. Không sigmoid trước BCEWithLogits.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/15-semantic-fcn.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
import torch.nn.functional as F
m=nn.Sequential(nn.Conv2d(3,32,3,stride=2,padding=1),nn.ReLU(),
    nn.Conv2d(32,3,1))
x=torch.randn(2,3,64,64)
y=torch.randint(0,3,(2,64,64)); y[:,0,:]=255
z=F.interpolate(m(x),size=y.shape[-2:],mode='bilinear',align_corners=False)
loss=F.cross_entropy(z,y,ignore_index=255)
loss.backward()
assert z.argmax(1).shape==y.shape
print(tuple(z.shape),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Baseline FCN nhỏ hoặc U-Net ResNet18, crop vừa GPU, evaluate trên full image hoặc tiling có overlap. Đếm positive pixels và ảnh không foreground. Trước backbone lớn hãy kiểm tra augmentation image/mask đồng bộ và metric reduction.

## 7. Chẩn đoán failure mode

Mask có giá trị không hợp lệ: resize bilinear nhầm. Output toàn background: class imbalance, label mapping hoặc crop quá ít positive. Dice train cao nhưng PQ thấp có thể do metric yêu cầu instance.

## 8. Tự kiểm tra trước khi chuyển bài

Tại sao segmentation mask không được resize bilinear? Vì sao semantic mask không biểu diễn được hai vật cùng class chạm nhau?

## 9. Nguồn gốc và tài liệu chính thức

- [FCN](https://arxiv.org/abs/1411.4038) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [Torchvision: model API](https://docs.pytorch.org/vision/main/models.html) — API khởi tạo model; weights=None. Với detection/segmentation cần tắt cả weights_backbone.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-segmentation](../../projects/cv-segmentation/README.md) và chạy [notebook từng bước](../../projects/cv-segmentation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
