# Blind super-resolution và mô hình hóa degradation thực tế

> CVV2 · 044/100 · Restoration and inverse imaging

## Vấn đề nghiên cứu

Bicubic downsampling không mô phỏng ảnh thực bị blur, noise, ringing và JPEG nhiều lần. SR model có thể đẹp trên synthetic benchmark nhưng tạo artifacts nặng trên ảnh camera/internet.

## Vì sao phương pháp tiếp theo xuất hiện?

ESRGAN tập trung perceptual/GAN SR với degradation đơn giản. Real-ESRGAN dùng high-order synthetic degradation, sinc filters và U-Net discriminator có spectral normalization để học blind restoration gần thực tế hơn.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

GT ảnh sạch đi qua nhiều chu kỳ blur→resize→noise→JPEG với tham số random; thứ tự một số bước cuối được randomize. Sinc kernels mô phỏng ringing/overshoot. Generator RRDB tạo HR; discriminator U-Net cung cấp local realism feedback. Pipeline training degradation là thành phần kiến trúc hệ thống quan trọng ngang generator.

```math
I_{LR}=\mathcal D_2(\mathcal D_1(I_{HR})),\quad L_G=\lambda_1L_{pixel}+\lambda_pL_{perceptual}+\lambda_aL_{adv}
```

SR hallucination có thể tạo text/chi tiết sai; perceptual score không là xác nhận nội dung chính xác. Synthetic distributions vẫn không phủ hết camera pipelines. Không tune degradation theo một vài ảnh test rồi gọi generalization. Đánh giá fidelity, perceptual quality và downstream OCR/forensics riêng nếu ứng dụng cần giữ facts.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Blind super-resolution và mô hình hóa degradation thực tế](../../docs/assets/papers-v2/cvv2-044.webp)

*Hình gốc · Figure 2 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2107.10833#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình degradation có hai stages và final sinc/JPEG/resizing. Đây là data-generation graph; không coi các khối đó là inference layers của generator.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab một degradation chain dùng torchvision functional: chỉ minh họa blur/downsample/noise, không có JPEG/high-order đầy đủ.

Chạy: `python examples/cvv2/044-real-esrgan.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
from torchvision.transforms.functional import gaussian_blur
x=torch.rand(1,3,64,64);blur=gaussian_blur(x,[5,5],[1.1,1.1])
lr=F.interpolate(blur,scale_factor=.25,mode='bicubic',align_corners=False)
lr=(lr+.03*torch.randn_like(lr)).clamp(0,1)
assert lr.shape==(1,3,16,16)
print('synthetic LR range:',lr.min().item(),lr.max().item())
```

## Câu hỏi và ablation cần tự trả lời

Ablate first/second-order degradation, đánh giá trên unseen degradation distributions. Tạo bảng text nhỏ để xem GAN có sinh ký tự sai dù ảnh sắc hơn không.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2107.10833)
- [PDF gốc](https://arxiv.org/pdf/2107.10833)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-restoration](../../projects/cv-restoration/README.md) và chạy [notebook từng bước](../../projects/cv-restoration/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
