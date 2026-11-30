# Mask R-CNN: instance segmentation từ proposal tới mask từng vật

> VISION-21 · Instance · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Dataset cần boxes[Ni,4], labels[Ni] và masks[Ni,H,W] nhị phân. Đây là một mask riêng mỗi vật, khác semantic[H,W]. Nếu chỉ có semantic GT, chuyển component thành instance là pseudo annotation với giả định và lỗi riêng; không gọi là nhãn thật.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Faster R-CNN | Chỉ có box, không đường viền vật. | Thêm nhánh mask song song class/box. |
| 2 | RoI Pool quantization | Lệch feature gây mask kém chính xác. | RoIAlign lấy mẫu bilinear để giảm lệch tọa độ. |
| 3 | Mask resolution thấp | Sợi mảnh dài/box lớn khó giữ chi tiết. | Tăng mask resolution hoặc thử full-image instance head. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Mask R-CNN: instance segmentation từ proposal tới mask từng vật](../../docs/assets/diagrams/vision-21.svg)

Backbone/FPN→RPN→RoIAlign. Class và bbox heads dùng RoI features; mask branch là FCN nhỏ ra mask cho từng class hoặc class-agnostic theo thiết kế. Trong bản chuẩn class-specific, loss mask chỉ dùng channel của class GT trên positive RoIs, nên pixel mask không cạnh tranh softmax giữa các class. Inference paste mask RoI về tọa độ ảnh gốc. Nếu box bỏ sót phần vật, mask head không thể tự bao phủ vùng ngoài RoI.

## 4. Loss, decoding và metric

Loss = RPN + class + box + mask BCE. Metric mask AP hoặc PQ tùy đề; bbox AP tốt chưa đảm bảo mask AP tốt. Mask output Torchvision thường [Ni,1,H,W] probability khi eval. Dùng threshold val; giữ cùng resize pipeline khi so semantic→instance.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/21-mask-rcnn.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn
m=maskrcnn_resnet50_fpn(weights=None,weights_backbone=None,
    num_classes=2,min_size=64,max_size=96,
    rpn_pre_nms_top_n_test=30,rpn_post_nms_top_n_test=10,
    box_detections_per_img=5,box_score_thresh=0.).eval()
with torch.inference_mode():
    out=m([torch.rand(3,64,64)])[0]
assert out['masks'].shape[1:]==(1,64,64)
print({k:tuple(v.shape) for k,v in out.items()})
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Thử sau U-Net+components/watershed nếu merge instances là lỗi chính và có GT instance. Giảm proposal count, min_size và backbone nếu budget chật. Visualize GT mask/box correspondence trước train: mỗi mask phải nằm trong box đúng của nó.

## 7. Chẩn đoán failure mode

Mask toàn0 sau transform: interpolation/ID nhầm. Tách instance semantic bằng màu sai: background ID không đúng. PQ kém sợi mảnh có thể vì coarse mask branch, không chỉ thiếu epoch.

## 8. Tự kiểm tra trước khi chuyển bài

Vì sao RoIAlign có ích cho mask? Tại sao box recall thấp giới hạn mask recall?

## 9. Nguồn gốc và tài liệu chính thức

- [Mask R-CNN](https://arxiv.org/abs/1703.06870) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [Torchvision tutorial](https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html) — Dataset masks và predictors.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-instance](../../projects/cv-instance/README.md) và chạy [notebook từng bước](../../projects/cv-instance/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
