# Keypoint và pose: từ tọa độ regression tới heatmap

> VISION-23 · Localization · Ưu tiên B · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Mỗi object có K điểm và visibility. Có thể predict [B,K,2] tọa độ hoặc [B,K,h,w] heatmaps. Multi-person pose còn cần ghép keypoints về đúng người: top-down dùng box từng người, bottom-up phát hiện điểm rồi grouping.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Regression tọa độ trực tiếp | Đa nghiệm hoặc che khuất làm trung bình vị trí vô nghĩa. | Heatmap biểu diễn phân bố vị trí. |
| 2 | Heatmap argmax | Độ phân giải gây lượng tử hóa. | Offset/subpixel decode hoặc soft-argmax. |
| 3 | Nhiều người | Điểm cùng loại cần assignment về identity. | Top-down crops hoặc bottom-up association. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Keypoint và pose: từ tọa độ regression tới heatmap](../../docs/assets/diagrams/vision-23.svg)

Heatmap target thường là Gaussian quanh(x,y), widthσ xác định mức dung sai. Backbone/decoder trả K maps; argmax từng map chuyển grid về ảnh gốc. Flip augmentation phải đổi cả tọa độ và semantic index trái/phải. Soft-argmax lấy kỳ vọng nhưng khi hai đỉnh mạnh có thể ra điểm giữa không hợp lý. Visibility0 không nên bị ép regression tới tọa độ0 nếu điểm không được annotate.

## 4. Loss, decoding và metric

MSE heatmap hoặc distribution-based loss; visibility mask chỉ đưa điểm hợp lệ vào loss. PCK dùng khoảng cách chuẩn hóa theo object scale; OKS dùng scale và keypoint-specific sigma. Accuracy class không phù hợp. Code minh họa heatmap head không phải full pose detector.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/23-keypoints.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
head=nn.Conv2d(32,3,1)
z=head(torch.randn(2,32,16,16))
target=torch.zeros_like(z); target[:,:,8,5]=1
visible=torch.tensor([[1.,1.,0.],[1.,0.,1.]])
per=(z-target).square().mean((-2,-1))
loss=(per*visible).sum()/visible.sum().clamp_min(1)
loss.backward()
index=z.flatten(2).argmax(-1)
xy=torch.stack([index%16,index//16],dim=-1)
assert xy.shape==(2,3,2)
print(xy.tolist(),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Bắt đầu một object/crop với3–5 điểm, overfit vài ảnh có overlay. So direct regression với heatmap cùng backbone. Khi nhiều người, kiểm tra detector recall trước nâng pose head. Chọn heatmap resolution theo precision metric.

## 7. Chẩn đoán failure mode

Keypoint nằm đúng crop nhưng sai full image: inverse affine/pad. Trái phải bị đảo: flip mapping. Loss thấp mà PCK kém: target Gaussian/coordinate scale sai hoặc quá nhiều invisible points chi phối.

## 8. Tự kiểm tra trước khi chuyển bài

Một heatmap có hai đỉnh thì soft-argmax có thể sai thế nào? Flip ảnh phải đổi thêm gì ngoài x?

## 9. Nguồn gốc và tài liệu chính thức

- [Torchvision: model API](https://docs.pytorch.org/vision/main/models.html) — API khởi tạo model; weights=None. Với detection/segmentation cần tắt cả weights_backbone.
- [Torchvision keypoint API](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.detection.keypointrcnn_resnet50_fpn.html) — Keypoints và visibility trong target.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-keypoint](../../projects/cv-keypoint/README.md) và chạy [notebook từng bước](../../projects/cv-keypoint/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
