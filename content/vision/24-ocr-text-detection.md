# OCR detection: tìm vùng chữ trước khi đọc chữ

> VISION-24 · OCR · Ưu tiên A · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Text detection trả box hoặc polygon của vùng chữ; không trả transcript. Recognition nhận crop và sinh chuỗi là bài riêng. Word-level, line-level, quadrilateral và curved text có target khác nhau; cần chốt đơn vị annotation trước chọn model.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Detector bbox chung | Text dài, nghiêng hoặc cong không khớp box ngang. | Polygon/segmentation text detector. |
| 2 | Probability map threshold | Threshold cứng không học được và chữ gần nhau dính. | DBNet thêm threshold map và differentiable binarization. |
| 3 | Tìm vùng chữ tốt | Crop có phối cảnh, thứ tự đọc và recognition errors. | Rectify polygon rồi recognizer; đánh giá pipeline end-to-end. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc OCR detection: tìm vùng chữ trước khi đọc chữ](../../docs/assets/diagrams/vision-24.svg)

DB-style head dự đoán probability P và threshold T, soft binary B̂=σ(k(P−T)). Target shrunk text region giúp tách chữ gần nhau; sau threshold thường tìm contour và unclip về vùng chữ. Threshold map là nhãn được xây từ polygon, không phải một constant hoàn toàn tùy ý. OCR chữ Nôm có thể chỉ yêu cầu nhận diện ký tự trong crop; nếu vậy không cần detection cả trang. Code minh họa head DB, thiếu polygon target generation và postprocess đầy đủ.

## 4. Loss, decoding và metric

Probability BCE, binary-map loss và threshold-map regression có vùng mask hợp lệ. Metric detection thường polygon IoU + precision/recall/Hmean; CER/WER là recognition. Tách lỗi missed region khỏi wrong transcript khi cải thiện.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/24-ocr-text-detection.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
import torch.nn.functional as F
head=nn.Conv2d(32,2,1)
z=head(torch.randn(2,32,32,32))
p=z[:,:1].sigmoid(); t=z[:,1:].sigmoid()
soft_binary=torch.sigmoid(20*(p-t))
y=torch.zeros_like(p); y[:,:,10:20,3:28]=1
loss=F.binary_cross_entropy_with_logits(z[:,:1],y)
loss=loss+F.binary_cross_entropy(soft_binary.clamp(1e-6,1-1e-6),y)
loss.backward()
assert soft_binary.shape==(2,1,32,32)
print(float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Nếu ảnh đã crop dòng chữ, bỏ detector để tiết kiệm. Nếu full page, baseline bbox detector hoặc segmentation chữ, sau đó rectification và CRNN. Thử resize đủ để nét chữ còn vài pixel, không ưu tiên backbone lớn trước.

## 7. Chẩn đoán failure mode

Các dòng dính: shrink/unclip/threshold, không chắc do encoder. Text nhỏ biến mất: input scale. Polygon order sai làm perspective transform lộn crop. Aug flip ngang làm chuỗi đảo, không dùng như classification thông thường.

## 8. Tự kiểm tra trước khi chuyển bài

Text detection Hmean và recognition CER đo hai lỗi gì? Vì sao shrunk region giúp chữ gần nhau bớt dính?

## 9. Nguồn gốc và tài liệu chính thức

- [DBNet](https://arxiv.org/abs/1911.08947) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [DB implementation tác giả](https://github.com/MhLiao/DB) — Full polygon target và postprocess.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ocr](../../projects/cv-ocr/README.md) và chạy [notebook từng bước](../../projects/cv-ocr/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
