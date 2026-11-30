# Swin và feature pyramid: feature toàn cục cần nhiều scale

> VISION-05 · Backbone · Ưu tiên B · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Dense prediction cần định vị theo pixel hoặc object, nên một vector CLS không đủ. Cần các feature [B,Ci,Hi,Wi] ở nhiều stride. Swin tạo hierarchy bằng patch merging; FPN là neck tổng hợp nhiều scale, có thể ghép với CNN hoặc transformer hierarchy.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | ViT một scale | Feature coarse khó giữ vật nhỏ và decoder phải tự phục hồi nhiều chi tiết. | Tạo stage đa scale. |
| 2 | Window attention | Giảm chi phí nhưng các cửa sổ bị tách nhau. | Shift window để trao đổi qua biên cửa sổ. |
| 3 | Hierarchy + FPN | Scale có ngữ nghĩa khác nhau; neck rộng tốn RAM. | Chuẩn hóa channel và kiểm tra đóng góp từng level. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Swin và feature pyramid: feature toàn cục cần nhiều scale](../../docs/assets/diagrams/vision-05.svg)

C2,C3,C4,C5 có stride ví dụ4,8,16,32. FPN lateral1×1 đưa mọi Ci về D channel; từ trên xuống upsample P5 rồi cộng lateral C4 để tạo P4, tiếp tục tới P2. Conv3×3 sau cộng giảm aliasing. Phép cộng yêu cầu cùng shape, khác concat của U-Net. Shifted windows nối thông tin xuyên cửa sổ qua nhiều layer; không biến mỗi layer thành global attention. Patch merging giảm token và tăng channel, làm neck tự nhiên hơn ViT một scale.

## 4. Loss, decoding và metric

Neck chưa có loss riêng nếu chỉ dùng task loss ở head. Đánh giá AP_small cho detection hoặc IoU theo object size cho segmentation. Nếu thêm P2 làm recall tăng nhưng false positive tăng, cần xem phân bổ sample và threshold thay vì chỉ kết luận scale thấp tốt.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/05-swin-fpn.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from collections import OrderedDict
from torchvision.ops import FeaturePyramidNetwork
features = OrderedDict(c2=torch.randn(2,32,32,32),
    c3=torch.randn(2,64,16,16),c4=torch.randn(2,128,8,8))
neck = FeaturePyramidNetwork([32,64,128],64)
out = neck(features)
assert out['c2'].shape == (2,64,32,32)
print({k:tuple(v.shape) for k,v in out.items()})
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Bắt đầu FPN trên backbone quen thuộc, thay encoder sau. So dùng P3–P5 với P2–P5 nếu vật nhỏ. Giữ D=64/128 để rẻ; chỉ mở rộng khi head underfit. Với Swin scratch, dành thời gian đo throughput và augment thay vì mặc định pretrained recipe.

## 7. Chẩn đoán failure mode

Sai spatial alignment thường do interpolate scale_factor khi ảnh lẻ; dùng size chính xác của lateral. Nếu peak RAM tăng bất thường, kiểm tra P2 và batch. Đừng đưa logits class vào FPN.

## 8. Tự kiểm tra trước khi chuyển bài

FPN là backbone, neck hay head? Vì sao feature độ phân giải cao nhưng ngữ nghĩa yếu cần nhánh top-down?

## 9. Nguồn gốc và tài liệu chính thức

- [Swin](https://arxiv.org/abs/2103.14030) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [FPN](https://arxiv.org/abs/1612.03144) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-classification](../../projects/cv-classification/README.md) và chạy [notebook từng bước](../../projects/cv-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
