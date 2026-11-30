# IoU, NMS, AP: lỗi evaluation có thể che lỗi kiến trúc

> VISION-14 · Detection · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Detection yêu cầu đúng class, vị trí và số lượng. Mỗi prediction có box+score+class; mỗi GT thường chỉ match tối đa một prediction ở một IoU threshold. Confidence threshold, NMS threshold và IoU threshold của metric là ba khái niệm khác nhau.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Đếm box đúng ở threshold0.5 | Một threshold không phản ánh thứ hạng confidence. | PR curve và AP xét danh sách xếp hạng. |
| 2 | Hard NMS | Xóa box overlap, có thể mất người đứng sát nhau. | Tune NMS hoặc Soft-NMS khi dữ liệu crowded. |
| 3 | Tune theo public LB nhiều lần | Overfit mẫu test và đánh giá dao động. | Chốt trên held-out/OOF, log mọi thay đổi. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc IoU, NMS, AP: lỗi evaluation có thể che lỗi kiến trúc](../../docs/assets/diagrams/vision-14.svg)

IoU = diện tích giao / diện tích hợp. NMS chọn score cao nhất rồi loại box cùng class có IoU vượt ngưỡng; nó không biết GT. AP xây đường precision/recall khi đi theo score giảm dần sau matching. COCO dùng nhiều IoU thresholds và các quy tắc max detections/area/crowd; một đoạn tự viết AP50 đơn giản không thay thế COCO evaluator. Với bbox rất nhỏ, lệch1–2 pixel có thể làm IoU giảm lớn dù nhìn trực quan gần đúng.

## 4. Loss, decoding và metric

Không dùng loss train để suy ra AP. Theo dõi AP50 và AP75, AP_small/medium/large nếu evaluator hỗ trợ. NMS class-agnostic có thể xóa vật lớp khác. Đừng filter score quá cao trước khi chấm AP vì làm mất phần recall curve.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/14-detection-evaluation.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torchvision.ops import box_iou, batched_nms
boxes=torch.tensor([[0.,0.,10.,10.],[1.,1.,11.,11.],[1.,1.,11.,11.]])
scores=torch.tensor([.9,.8,.7]); classes=torch.tensor([1,1,2])
iou=box_iou(boxes,boxes)
keep=batched_nms(boxes,scores,classes,.5)
assert keep.tolist()==[0,2]
assert torch.allclose(iou.diag(),torch.ones(3))
print('IoU',iou.tolist(),'class-aware keep',keep.tolist())
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Lưu predictions val một lần. Thử score cutoff thấp hợp lý và NMS0.3/0.5/0.7 trên cùng file predictions, ghi thời gian. Xem20 false positives và20 false negatives, phân loại localization/class/missing/duplicate rồi mới chọn model nâng cấp.

## 7. Chẩn đoán failure mode

AP0 trong khi vẽ đẹp: check label ID, image ID, xywh/xyxy, scale và evaluator category mapping. AP50 cao AP75 thấp: box regression hoặc resize. Recall bị trần: max_detections hoặc query/proposal count.

## 8. Tự kiểm tra trước khi chuyển bài

Score threshold0.5 và metric IoU0.5 có cùng ý nghĩa không? Một GT bị đoán3 box thì evaluator xử lý thế nào?

## 9. Nguồn gốc và tài liệu chính thức

- [Torchvision ops](https://docs.pytorch.org/vision/main/ops.html) — box_iou, batched_nms.
- [COCO evaluator chính thức](https://github.com/cocodataset/cocoapi) — Dùng evaluator thật thay vì AP tự viết thiếu quy tắc.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-detection](../../projects/cv-detection/README.md) và chạy [notebook từng bước](../../projects/cv-detection/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
