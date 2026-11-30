# Large-mask inpainting với Fourier receptive field

> CVV2 · 048/100 · Restoration and inverse imaging

## Vấn đề nghiên cứu

Large-hole inpainting cần ngữ cảnh toàn cục và cấu trúc lặp như cửa sổ; local convolution receptive field nhỏ dễ tạo texture rời rạc khi vùng thiếu lớn.

## Vì sao phương pháp tiếp theo xuất hiện?

Partial/gated conv cải thiện mask handling. LaMa dùng fast Fourier convolutions để có global receptive field ngay từ lớp đầu và huấn luyện masks lớn/đa dạng với high-receptive-field perceptual loss. Kiến trúc và mask distribution cùng tạo khả năng tổng quát resolution.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Input concat corrupted image và mask. FFC chia local/global branches; global branch FFT2→trộn real/imag channels bằng learned transforms→inverse FFT, trao đổi với local features. Decoder trả image; loss gồm reconstruction/perceptual/adversarial theo thiết kế paper. Output có thể composite giữ pixels ngoài mask.

```math
Y_g=\mathcal F^{-1}(g_\theta(\mathcal F(X_g))),\quad \hat I=(1-M)\odot I+M\odot f_\theta(I\odot(1-M),M)
```

Global spectral interaction không có nghĩa hiểu semantics hoàn hảo; hallucinated content chưa chắc đúng. FFT boundary periodicity và mismatch mask types gây artifacts. Đánh giá theo hole area/shape và out-of-training resolution, không chỉ mean FID. Lab chỉ FFT roundtrip/filter minh họa receptive field.

<!-- OWN_FLOW_START -->
## Sơ đồ cơ chế để đối chiếu

![Sơ đồ giải thích tự vẽ: Large-mask inpainting với Fourier receptive field](../../docs/assets/flows-v2/cvv2-048.svg)

*Sơ đồ giải thích tự vẽ từ cơ chế trong bài. Các nhánh train/inference cần đọc cùng phần mô tả và hình paper phía dưới.*
<!-- OWN_FLOW_END -->

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Large-mask inpainting với Fourier receptive field](../../docs/assets/papers-v2/cvv2-048.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2109.07161#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình method scheme có FFC, mask generation và loss, khác hình trước/sau inpainting. Theo local/global split trong Fourier block để tránh hiểu là FFT ảnh một lần ở input.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab low-pass spectral processing và kiểm tra inverse output shape/real-valued; chưa có learned FFC branches.

Chạy: `python examples/cvv2/048-lama.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.zeros(1,1,16,16);x[:,:,8,8]=1
z=torch.fft.rfft2(x);fy=torch.fft.fftfreq(16)[:,None];fx=torch.fft.rfftfreq(16)[None,:]
filt=torch.exp(-30*(fy*fy+fx*fx));y=torch.fft.irfft2(z*filt,s=(16,16))
assert y.shape==x.shape and y[0,0,7,8]>0
print('global spectral response sum:',y.sum().item())
```

## Câu hỏi và ablation cần tự trả lời

Giữ backbone, đổi mask distribution; so train512/test1024 với cùng relative hole size. Tách visual plausibility và factual reconstruction khi ground truth không duy nhất.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2109.07161)
- [PDF gốc](https://arxiv.org/pdf/2109.07161)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-restoration](../../projects/cv-restoration/README.md) và chạy [notebook từng bước](../../projects/cv-restoration/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
