# SegFormer: hierarchical transformer + MLP decoder

> VISION-18 · Segmentation · Ưu tiên B · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Semantic logits [B,C,h,w] có thể nhỏ hơn mask gốc; luôn resize logits trước metric hoặc dùng loss model hỗ trợ label resolution. Hierarchical encoder tạo feature nhiều scale, decoder đơn giản hóa phần fusion.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | ViT + decoder nặng | Feature một scale khó phục vụ dense prediction. | Hierarchical overlapping patch embedding. |
| 2 | SegFormer multi-scale encoder | Attention vẫn tốn compute; scratch có thể data-hungry. | Bắt đầu B0/tiny và đo learning curve. |
| 3 | MLP decoder | Nhẹ nhưng biên rất mảnh vẫn khó. | Thử higher resolution hoặc boundary supervision trước model lớn. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc SegFormer: hierarchical transformer + MLP decoder](../../docs/assets/diagrams/vision-18.svg)

Encoder MiT dùng overlapping patch embeddings và spatial reduction trong attention: query ở resolution hiện tại, key/value được giảm số vị trí. Các stage tạo C1…C4; mỗi feature được chiếu về cùng channel, upsample tới grid chung, concat rồi fuse. Không dùng absolute positional encoding kiểu ViT gốc, nhưng overlap conv và Mix-FFN vẫn cung cấp thông tin vị trí. Không có PE không có nghĩa mô hình bất biến mọi hoán vị pixel.

## 4. Loss, decoding và metric

CE với ignore_index cho multiclass. Với binary có thể tự lấy logits1 channel và dùng BCE/Dice; tránh nhầm num_labels1 của từng implementation. mIoU sau upsample cần thống nhất align_corners và interpolation. Code dùng3 class để tránh special-case binary API.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/18-segformer.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation
cfg=SegformerConfig(num_labels=3,depths=[1,1,1,1],
    hidden_sizes=[16,32,64,128],num_attention_heads=[1,2,4,8],
    decoder_hidden_size=32)
m=SegformerForSemanticSegmentation(cfg)
x=torch.randn(2,3,64,64); y=torch.randint(0,3,(2,64,64))
z=m(pixel_values=x).logits
z=F.interpolate(z,size=(64,64),mode='bilinear',align_corners=False)
loss=F.cross_entropy(z,y); loss.backward()
assert z.shape==(2,3,64,64)
print(tuple(z.shape),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Thử tiny config scratch trước, so U-Net/FPN cùng budget. Nếu val tốt ở object lớn nhưng biên nhỏ kém, inspect output stride và crop thay vì tăng encoder. Thêm transformer chỉ hợp khi có evidence thiếu ngữ cảnh xa.

## 7. Chẩn đoán failure mode

Label0 có thể bị processor coi background rồi reduce_labels; không áp dụng processor pretrained nếu schema của đề khác. Output shape h,w thấp là bình thường, đừng resize mask bilinear để khớp.

## 8. Tự kiểm tra trước khi chuyển bài

Không dùng absolute PE có nghĩa không có thông tin vị trí không? Spatial reduction giảm phần nào của attention?

## 9. Nguồn gốc và tài liệu chính thức

- [SegFormer](https://arxiv.org/abs/2105.15203) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [SegFormer API](https://huggingface.co/docs/transformers/model_doc/segformer) — Config và semantic logits.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-segmentation](../../projects/cv-segmentation/README.md) và chạy [notebook từng bước](../../projects/cv-segmentation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
