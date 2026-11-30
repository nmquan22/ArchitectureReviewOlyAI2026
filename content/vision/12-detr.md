# DETR và Deformable DETR: detection như dự đoán một tập

> VISION-12 · Detection · Ưu tiên B · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Số object thay đổi nhưng model dùng Q queries cố định, output [B,Q,C+1] và [B,Q,4]. Có thêm no-object; Q phải đủ lớn cho số vật tối đa cần biểu diễn. Không dùng thứ tự annotation làm thứ tự output vì tập bbox không có thứ tự tự nhiên.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Dense detector + NMS | Nhiều output cùng vật, nhiều thiết kế thủ công. | Set prediction với one-to-one matching. |
| 2 | DETR global attention | Hội tụ và feature vật nhỏ có thể khó. | Deformable attention lấy ít điểm trên nhiều scale. |
| 3 | Transformer detector scratch | Recipe và budget có thể vượt bài thi. | Dùng làm kiến thức; chỉ thử sau baseline detector ổn. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc DETR và Deformable DETR: detection như dự đoán một tập](../../docs/assets/diagrams/vision-12.svg)

Backbone tạo image tokens; encoder trao đổi ngữ cảnh; decoder object queries cross-attend tới ảnh rồi ra class và box song song. Hungarian matching tối ưu chi phí class+L1+GIoU giữa Q predictions và N ground truth; không đạo hàm qua phép gán, nhưng loss trên các cặp được gán có gradient. Query không cố định là “người thứ nhất” hay “góc trên trái”. Deformable attention dùng learned sampling offsets quanh reference points thay vì attention dày tới mọi pixel.

## 4. Loss, decoding và metric

Matched queries nhận class/box loss, unmatched queries học no-object. Code dưới chỉ minh họa matching, không phải full DETR. Khi dùng Transformers DetrConfig, cần use_pretrained_backbone=False, không chỉ bỏ checkpoint tổng. AP của paper pretrained không dự báo scratch 5 giờ.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/12-detr.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from scipy.optimize import linear_sum_assignment
from torchvision.ops import generalized_box_iou
pred = torch.tensor([[.1,.1,.4,.4],[.5,.5,.9,.9],
    [.12,.12,.42,.42]],requires_grad=True)
gt = torch.tensor([[.11,.1,.4,.41],[.52,.5,.9,.88]])
cost = torch.cdist(pred,gt,p=1) - generalized_box_iou(pred,gt)
rows,cols = linear_sum_assignment(cost.detach().numpy())
loss = torch.nn.functional.l1_loss(pred[rows],gt[cols])
loss.backward()
assert len(rows) == len(gt)
print('query→GT',list(zip(rows.tolist(),cols.tolist())))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Đầu tiên hiểu matching bằng ví dụ nhỏ. Nếu thực nghiệm, giảm layer, query count theo mật độ và dùng multi-scale implementation đã quen. So val theo wall clock với Faster R-CNN/FCOS; không vì NMS-free mà chấp nhận hội tụ kém.

## 7. Chẩn đoán failure mode

N vật > Q thì recall bị chặn. Duplicate prediction có thể do assignment/loss chưa học, không tự thêm NMS rồi cho rằng vẫn đang đo formulation gốc. Box code thư viện có thể cxcywh normalized, khác xyxy Torchvision.

## 8. Tự kiểm tra trước khi chuyển bài

Tại sao không dùng annotation order để train Q output? Vì sao Hungarian matching không cần differentiable?

## 9. Nguồn gốc và tài liệu chính thức

- [DETR](https://arxiv.org/abs/2005.12872) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [Transformers DETR API](https://huggingface.co/docs/transformers/model_doc/detr) — Kiểm tra config backbone và định dạng output.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-detection](../../projects/cv-detection/README.md) và chạy [notebook từng bước](../../projects/cv-detection/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
