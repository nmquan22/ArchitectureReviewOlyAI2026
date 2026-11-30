# Tracking: detection + motion + appearance association

> VISION-27 · Video · Ưu tiên B · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Mỗi frame có detections; output cần thêm track ID nhất quán qua thời gian. Detection class đúng không đảm bảo identity đúng. Chia theo video/scene để tránh frames liền kề vào hai split. Không trộn annotation identity của các video thành cùng ID toàn cục vô tình.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Detect từng frame | Không biết người nào là người ở frame trước. | Match boxes bằng IoU và motion. |
| 2 | SORT | Che khuất hoặc giao nhau gây ID switch. | DeepSORT thêm appearance embedding. |
| 3 | Appearance + motion | Domain mới hoặc đồ giống nhau vẫn nhầm. | Gating, track lifecycle và đánh giá ID-aware metric. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Tracking: detection + motion + appearance association](../../docs/assets/diagrams/vision-27.svg)

Kalman filter dự đoán trạng thái box; tính cost giữa predicted tracks và detections; Hungarian chọn one-to-one assignment; gating loại cặp quá xa/không hợp; update matched tracks, tạo track mới và giữ/lost/delete track theo tuổi. DeepSORT thêm khoảng cách feature ngoại hình. Detection confidence thấp có thể mang tín hiệu tiếp tục track nhưng cần thuật toán cụ thể để xử lý, không chỉ bỏ threshold.

## 4. Loss, decoding và metric

Nếu học re-ID dùng contrastive/triplet; association có thể không cần train. Metric IDF1/HOTA/MOTA tùy đề, mỗi metric nhấn mặt khác; frame AP không đo identity continuity. Code chỉ demo association, không full tracker.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/27-tracking.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torchvision.ops import box_iou
from scipy.optimize import linear_sum_assignment
tracks=torch.tensor([[0.,0.,10.,10.],[30.,0.,40.,10.]])
dets=torch.tensor([[31.,0.,41.,10.],[1.,0.,11.,10.],[60.,0.,70.,10.]])
iou=box_iou(tracks,dets)
r,c=linear_sum_assignment((1-iou).numpy())
matches=[(int(a),int(b)) for a,b in zip(r,c) if iou[a,b]>.3]
assert matches==[(0,1),(1,0)]
print('track→detection',matches)
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Giữ detector cố định, thử IoU matching rồi motion gating trước appearance mạng lớn. Xem các đoạn crossing, occlusion, camera move. Báo số ID switches và false tracks. Ưu tiên detector recall khi nhiều track bị ngắt do missing detections.

## 7. Chẩn đoán failure mode

Assignment ép match mọi cặp là sai: cần threshold để cho unmatched. Hungarian trả cặp nhưng không xác nhận chúng hợp lý. Camera pan mạnh làm motion model đơn giản lệch; appearance scratch ít data có thể chưa phân biệt.

## 8. Tự kiểm tra trước khi chuyển bài

Tại sao Hungarian vẫn cần gating? Detector AP tăng có chắc IDF1 tăng không?

## 9. Nguồn gốc và tài liệu chính thức

- [DeepSORT](https://arxiv.org/abs/1703.07402) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-tracking](../../projects/cv-tracking/README.md) và chạy [notebook từng bước](../../projects/cv-tracking/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
