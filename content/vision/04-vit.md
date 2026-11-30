# Vision Transformer: patch token, attention và data efficiency

> VISION-04 · Backbone · Ưu tiên B · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Ảnh được chuyển thành token patch để học quan hệ toàn cục. Với ảnh 64×64, patch16 có 16 token ảnh; thêm CLS thành 17. Khác nn.Embedding của NLP là lookup ID, patch embedding là phép chiếu pixel thật bằng Conv có kernel và stride bằng patch size.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | CNN | Tương tác xa cần nhiều lớp và downsample. | Cho mọi patch trao đổi trực tiếp qua self-attention. |
| 2 | ViT vanilla | Không có sẵn local bias mạnh; nhiều token tốn attention. | Giảm patch count hoặc dùng hierarchical/window attention. |
| 3 | ViT scratch nhỏ | Thêm attention chưa chắc học tốt với ít ảnh. | So CNN ở cùng dữ liệu và thời gian trước khi đầu tư lớn. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Vision Transformer: patch token, attention và data efficiency](../../docs/assets/diagrams/vision-04.svg)

Patch [B,3,H,W]→[B,N,D], cộng positional embedding rồi qua encoder blocks. Mỗi block có self-attention, MLP, normalization và residual. Attention tạo ma trận [B,h,N,N]; giảm patch size từ16 xuống8 làm số token tăng khoảng4 lần và phần attention theo N² tăng khoảng16 lần. CLS được học làm token tổng hợp, hoặc dùng mean pooling. Positional embedding phải thích ứng nếu đổi resolution; không được vô tình mismatch grid giữa train và inference.

## 4. Loss, decoding và metric

CE trên class logits. Với scratch và data ít, học quan hệ toàn cục không bù được việc thiếu local prior. Kiểm chứng bằng accuracy theo kích thước object; nếu object chỉ chiếm một phần patch, patch quá to có thể bỏ chi tiết. Đo memory trước khi tăng resolution.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/04-vit.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torchvision.models.vision_transformer import VisionTransformer
m = VisionTransformer(image_size=64,patch_size=8,num_layers=2,
    num_heads=4,hidden_dim=128,mlp_dim=256,num_classes=4)
z = m(torch.randn(2,3,64,64))
loss = torch.nn.functional.cross_entropy(z,torch.tensor([0,2]))
loss.backward()
assert z.shape == (2,4)
print(tuple(z.shape),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Thử ViT cực nhỏ 4 layers, hidden128–192, patch8/16; giữ CNN làm chuẩn. Warmup ngắn giúp tránh bước cập nhật đầu quá lớn. Trong 5 giờ, chỉ tiếp tục nếu đường val/giờ cạnh tranh với CNN. Không mặc định dùng ViT-B16 vì tên phổ biến.

## 7. Chẩn đoán failure mode

Sai positional shape: xem image_size, patch_size và số token. Train accuracy không lên: kiểm tra LR, augment, số token; model quá nhỏ hoặc regularization quá mạnh. CLS ngẫu nhiên không có tri thức trước khi học.

## 8. Tự kiểm tra trước khi chuyển bài

Patch size giảm một nửa khiến token count và attention memory đổi thế nào? Tại sao patch embedding không phải lookup bảng từ?

## 9. Nguồn gốc và tài liệu chính thức

- [ViT](https://arxiv.org/abs/2010.11929) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [Torchvision: model API](https://docs.pytorch.org/vision/main/models.html) — API khởi tạo model; weights=None. Với detection/segmentation cần tắt cả weights_backbone.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-classification](../../projects/cv-classification/README.md) và chạy [notebook từng bước](../../projects/cv-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
