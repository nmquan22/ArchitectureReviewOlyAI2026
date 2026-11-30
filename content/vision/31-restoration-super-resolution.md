# Restoration: denoising và super-resolution bằng residual CNN

> VISION-31 · Restoration · Ưu tiên B · Huấn luyện từ đầu nếu đề cấm checkpoint.

## 1. Bài toán và hợp đồng dữ liệu

Denoising input noisy→clean cùng resolution; SR input low-resolution→high-resolution r×. Cặp ảnh cần align và cùng color space. Nếu tạo degradation tổng hợp không giống test thật, model có thể tối ưu PSNR đẹp nhưng phục hồi sai domain.

## 2. Từ baseline tới nâng cấp: tại sao cần bước kế tiếp?

| Bước | Thiết kế | Lỗi hoặc giới hạn cần giải quyết | Động cơ của bước tiếp |
| --- | --- | --- | --- |
| 1 | Bicubic / filter | Không học cấu trúc ảnh riêng của data. | CNN học mapping hoặc residual. |
| 2 | CNN L1/MSE | Ảnh có thể mượt, thiếu texture. | Perceptual/adversarial loss chỉ khi metric và dữ liệu cho phép. |
| 3 | Upsample sớm | Feature map lớn tốn compute. | Xử lý low-res rồi PixelShuffle ở cuối. |

Các bước là lộ trình thử nghiệm đề xuất, không phải khẳng định mô hình sau luôn thắng mô hình trước. Đo cùng split, cùng ngân sách thời gian; phần giải thích thực hành dưới đây là phân tích thiết kế cho ôn thi.

## 3. Kiến trúc: theo dấu tensor

![Sơ đồ kiến trúc Restoration: denoising và super-resolution bằng residual CNN](../../docs/assets/diagrams/vision-31.svg)

Residual denoiser dự đoán noise hoặc clean residual quanh input, giúp tập trung sai khác. SR PixelShuffle chuyển[B,C·r²,H,W]→[B,C,rH,rW], không tự sinh tri thức nếu chưa học. Skip bicubic cho coarse structure; network học high-frequency residual. Không dùng generative hallucination nếu metric yêu cầu pixel chính xác hoặc chi tiết là chứng cứ. Code ví dụ tiny SR train scratch với cặp tensor, không mô phỏng data thật.

## 4. Loss, decoding và metric

L1 thường sắc hơn một số baseline MSE nhưng phải kiểm chứng; MSE tối ưu trực tiếp PSNR khi scale cố định. SSIM, PSNR cần đúng data_range, crop border, RGB/Y-channel theo đề. Denoising test không có clean GT cần quy trình đánh giá khác.

## 5. Code thư viện: ví dụ nhỏ chạy độc lập

Chạy từ thư mục repo: `python examples/vision/31-restoration-super-resolution.py`. Tensor tổng hợp dùng để kiểm tra API, shape và phép tính; kết quả in ra không phải chất lượng trên dữ liệu thật. Ví dụ tối giản có thể lược decoder hoặc head phụ; phạm vi được ghi trong code và phần phân tích.

```python
import torch
from torch import nn
import torch.nn.functional as F
m=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.ReLU(),
    nn.Conv2d(32,12,3,padding=1),nn.PixelShuffle(2))
low=torch.rand(2,3,16,16); high=torch.rand(2,3,32,32)
pred=F.interpolate(low,scale_factor=2,mode='bicubic',align_corners=False)+m(low)
loss=F.l1_loss(pred,high); loss.backward()
assert pred.shape==high.shape
print(tuple(pred.shape),float(loss.detach()))
```

## 6. Thử nghiệm trong ngân sách 5 giờ

Bicubic baseline, CNN nhỏ L1, rồi residual+PixelShuffle. Chọn patch train giúp batch đủ lớn. So degradation blur/noise phù hợp thay vì tăng depth vô hạn. Measure tile seams khi inference ảnh lớn.

## 7. Chẩn đoán failure mode

PSNR lệch lớn: range0…1 vs0…255, RGB/BGR, border crop. Checkerboard: upsample design hoặc training. Val trùng patch của cùng ảnh gây leakage; split ảnh gốc trước crop.

## 8. Tự kiểm tra trước khi chuyển bài

PixelShuffle có học weight không? Vì sao split sau khi crop patches có thể làm PSNR validation giả cao?

## 9. Nguồn gốc và tài liệu chính thức

- [SRCNN / SR](https://arxiv.org/abs/1501.00092) — Paper gốc: dùng để hiểu cơ chế, không suy ra mức tăng điểm cho đề thi.
- [PixelShuffle API](https://docs.pytorch.org/docs/stable/generated/torch.nn.PixelShuffle.html) — Channel-space rearrangement.

Ngày tra cứu: 30/11/2026. Môi trường ví dụ được ghim riêng trong `requirements.txt`; API của tài liệu live có thể mới hơn. Không chuyển điểm số pretrained trong paper thành kỳ vọng điểm scratch.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-restoration](../../projects/cv-restoration/README.md) và chạy [notebook từng bước](../../projects/cv-restoration/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
