# Nhiều vật thể: R-CNN → Fast R-CNN → Faster R-CNN

> VISION-09 · Detection · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Mỗi ảnh có Ni vật khác nhau. Dataset trả image FloatTensor [3,H,W] khoảng0…1 và dict boxes [Ni,4] xyxy pixel, labels [Ni] int64. Collate trả list thay vì stack mọi target thành tensor cố định. Class0 của Torchvision detector là background; object bắt đầu1.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | R-CNN + selective search | Chạy CNN riêng cho nhiều crop làm lặp feature extraction. | Fast R-CNN tính backbone một lần rồi pool vùng trên feature. |
| 2 | Fast R-CNN | Proposal ngoài mạng vẫn tốn thời gian. | Faster R-CNN dùng RPN chia sẻ backbone. |
| 3 | Faster R-CNN + FPN | Object nhỏ và proposal recall còn yếu. | Đo RPN recall, scale và anchors trước khi đổi head. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Nhiều vật thể: R-CNN → Fast R-CNN → Faster R-CNN](../../docs/assets/diagrams/vision-09.svg)

Cần phân biệt: R-CNN gốc không có RPN; selective search tạo region proposals. Faster R-CNN: ảnh→backbone/FPN→RPN(objectness+bbox)→proposal→RoI pooling/align→class+bbox refine. Anchor là box tham chiếu ở feature location; RPN dự đoán offset để sửa nó. RPN không đơn giản tạo vài nghìn box cố định rồi giữ nguyên. Two-stage dùng hai khâu dự đoán, không phải do crop ảnh chạy backbone hai lần. Torchvision model tự resize và normalize bên trong, nên tránh normalize hai lần.

## 4. Loss, decoding và metric

Training model(images,targets) trả dict loss: objectness, RPN box, classifier, box reg. Tổng các loss để backward. Evaluation model(images) trả list dict boxes/labels/scores. COCO AP trung bình nhiều IoU thresholds; AP50 đơn lẻ có thể che localization kém.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/09-faster-rcnn.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
m = fasterrcnn_resnet50_fpn(weights=None,weights_backbone=None,
    num_classes=3,min_size=64,max_size=96,
    rpn_pre_nms_top_n_train=50,rpn_post_nms_top_n_train=20,
    box_batch_size_per_image=16)
x = [torch.rand(3,64,64),torch.rand(3,64,64)]
targets = [dict(boxes=torch.tensor([[8.,8.,40.,48.]]),
    labels=torch.tensor([1])) for _ in x]
m.train()
losses = m(x,targets)
loss = sum(losses.values())
loss.backward()
assert torch.isfinite(loss)
print({k:float(v.detach()) for k,v in losses.items()})
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Bắt đầu min_size nhỏ phù hợp ảnh và max_size hữu hạn. Overfit10 ảnh rồi đo số proposal, box recall và class error. Nếu nhiều vật nhỏ, cải thiện input scale/anchors trước backbone lớn. Batch2–4 thường thực tế hơn classification nhưng phải đo VRAM.

## 7. Chẩn đoán failure mode

Loss NaN: zero-area boxes hoặc class ID vượt num_classes. Không vật: boxes shape[0,4], labels shape[0], không tạo box giả. train/eval API khác nhau nên inference phải model.eval().

## 8. Tự kiểm tra trước khi chuyển bài

RPN được đưa vào từ phiên bản nào? Vì sao Fast R-CNN vẫn cần thuật toán proposal bên ngoài?

## 9. Nguồn gốc và tài liệu chính thức

- [Faster R-CNN](https://arxiv.org/abs/1506.01497) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [Torchvision detection tutorial](https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html) — Hợp đồng Dataset, list images, boxes, labels và masks.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-detection](../../projects/cv-detection/README.md) và chạy [notebook từng bước](../../projects/cv-detection/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
