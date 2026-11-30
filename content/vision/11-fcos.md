# Anchor-free: FCOS, l/t/r/b và centerness

> VISION-11 · Detection · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Mỗi feature location là một điểm tham chiếu. Model dự đoán class, bốn khoảng cách từ điểm tới biên box và centerness. Anchor-free vẫn cần scale assignment, positive sampling và xử lý khi điểm nằm trong nhiều box. Không đồng nghĩa chỉ rải tâm rồi mọi thứ còn lại tự đơn giản.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Nhiều anchor ratios/scales | Phải chọn anchor phù hợp và match IoU. | Dùng location với regression tới bốn cạnh. |
| 2 | Per-pixel FCOS | Điểm gần biên thường cho box kém; box overlap gây mơ hồ. | Centerness và center sampling ưu tiên vùng đáng tin. |
| 3 | Dense local prediction | Dự đoán trùng vật vẫn cần lọc. | NMS hoặc đổi formulation sang set prediction. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Anchor-free: FCOS, l/t/r/b và centerness](../../docs/assets/diagrams/vision-11.svg)

Location(x,y), offsets l,t,r,b≥0 cho box(x−l,y−t,x+r,y+b). Centerness thường dựa tỷ lệ min/max của l/r và t/b; gần tâm có target cao. FPN level giới hạn kích thước vật được gán, giúp giảm ambiguity. Regression loss IoU có thể hữu ích cho anchor-based lẫn anchor-free: GIoU không phải điều kiện để mô hình được gọi anchor-free. Torchvision cài FCOS dùng hạ tầng AnchorGenerator với một box mỗi location cho stride; khái niệm thuật toán vẫn là point-based FCOS.

## 4. Loss, decoding và metric

Loss classification focal + bbox IoU + centerness BCE. Inference kết hợp class và centerness score rồi NMS. AP50 tốt còn AP75 yếu gợi ý localization. So recall theo size và vị trí object trong ảnh.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/11-fcos.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torchvision.models.detection import fcos_resnet50_fpn
m = fcos_resnet50_fpn(weights=None,weights_backbone=None,
    num_classes=3,min_size=64,max_size=96,score_thresh=.1).eval()
with torch.inference_mode():
    out = m([torch.rand(3,64,64)])[0]
assert out['boxes'].shape[-1] == 4
print(type(m).__name__,{k:tuple(v.shape) for k,v in out.items()})
```

## 6. Thử nghiệm trong ngân sách 5 giờ

FCOS scratch là một nhánh so sánh hợp lý khi anchors gây nhiều rắc rối. Bắt đầu cùng resize với detector trước; đo positive per level. Đừng thay loss, assignment và resolution đồng thời vì không biết yếu tố nào có ích.

## 7. Chẩn đoán failure mode

Offset âm dẫn tới box sai; dùng transform đầu ra của model chuẩn. Nếu mọi box rất lớn, kiểm tra đơn vị feature stride so với pixel. Center sampling quá chặt có thể bỏ object rất nhỏ.

## 8. Tự kiểm tra trước khi chuyển bài

Vì sao anchor-free vẫn cần assignment? GIoU có thể dùng cho anchor-based không?

## 9. Nguồn gốc và tài liệu chính thức

- [FCOS](https://arxiv.org/abs/1904.01355) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [Torchvision: model API](https://docs.pytorch.org/vision/main/models.html) — API khởi tạo model; weights=None. Với detection/segmentation cần tắt cả weights_backbone.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-detection](../../projects/cv-detection/README.md) và chạy [notebook từng bước](../../projects/cv-detection/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
