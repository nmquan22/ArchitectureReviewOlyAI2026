# Mask queries và panoptic: MaskFormer / Mask2Former

> VISION-22 · Instance · Ưu tiên B · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Semantic cần class/pixel; instance cần class+mask/object; panoptic cần class và instance ID cho things, class vùng stuff cho nền như trời/đường. Mask classification dùng Q queries, mỗi query có class score và một mask toàn ảnh, rồi decode theo nhiệm vụ.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Pixel classifier | Không biểu diễn riêng danh tính từng vật. | Dự đoán một tập mask và class bằng queries. |
| 2 | MaskFormer global cross-attention | Attention tới nhiều pixel không liên quan. | Mask2Former dùng mask dự đoán giới hạn vùng attention. |
| 3 | Unified formulation | Cài đặt và matching phức tạp, scratch khó hơn baseline nhỏ. | Hiểu cơ chế, chỉ triển khai khi evaluator cần và budget đủ. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Mask queries và panoptic: MaskFormer / Mask2Former](../../docs/assets/diagrams/vision-22.svg)

Pixel decoder tạo mask feature[B,D,H′,W′]. Query decoder trả mask embedding[B,Q,D] và class logits[B,Q,C+1]. Dot-product tạo mask logits bằng einsum bqd,bdhw→bqhw. Mask2Former dùng vùng mask để giới hạn cross-attention và multi-scale features. Đây không phải chỉ semantic head thêm threshold rồi thành instance: matching dạy query gắn với các vùng riêng. No-object query phải được xử lý khi decode. Stuff regions có quy tắc merge khác thing instances.

## 4. Loss, decoding và metric

Set matching kết hợp class, mask BCE và Dice, thường sampling points để giảm chi phí. PQ áp dụng panoptic hoặc một số instance challenge; cần evaluator cụ thể. Code dưới chỉ kiểm tra query-to-mask projection và loss, chưa gồm decoder/matcher đầy đủ.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/22-mask-queries-panoptic.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
import torch.nn.functional as F
queries=torch.randn(2,5,32,requires_grad=True)
pixels=torch.randn(2,32,16,16,requires_grad=True)
mask_logits=torch.einsum('bqd,bdhw->bqhw',queries,pixels)
# Demo một query matched; full training cần matcher và class/no-object loss.
target=torch.zeros(2,16,16); target[:,4:12,4:12]=1
loss=F.binary_cross_entropy_with_logits(mask_logits[:,0],target)
loss.backward()
assert mask_logits.shape==(2,5,16,16)
print(tuple(mask_logits.shape),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Với 5 giờ, U-Net/Mask R-CNN vẫn là baseline cần giữ. Dùng query formulation nếu vật overlap hoặc cần panoptic và bạn đã có implementation quen. Ablation đầu tiên là GT/target/matching đúng, không phải số decoder layers.

## 7. Chẩn đoán failure mode

Tất cả query mask giống nhau: collapse, matching hoặc symmetry chưa phá. Q quá ít chặn recall. Xóa overlap vô điều kiện có thể sai instance evaluation nơi mask được phép overlap.

## 8. Tự kiểm tra trước khi chuyển bài

Mask query khác channel semantic thế nào? Panoptic khác instance ở cách xử lý stuff và overlap ra sao?

## 9. Nguồn gốc và tài liệu chính thức

- [Mask2Former](https://arxiv.org/abs/2112.01527) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [Panoptic Segmentation](https://arxiv.org/abs/1801.00868) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-instance](../../projects/cv-instance/README.md) và chạy [notebook từng bước](../../projects/cv-instance/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
