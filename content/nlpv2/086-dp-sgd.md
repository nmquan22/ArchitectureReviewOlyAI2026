# Privacy-preserving text learning và per-example gradient clipping

> NLPV2 · 086/100 · Forensics, privacy and interpretability

## Vấn đề nghiên cứu

DP-SGD muốn giới hạn tác động của một đơn vị dữ liệu lên mô hình. Chỉ thêm noise vào gradient trung bình mà không chặn đóng góp từng example không cho sensitivity bound cần thiết.

## Vì sao phương pháp tiếp theo xuất hiện?

DP-SGD kết hợp per-example gradient clipping, Gaussian noise và privacy accounting. Clipping, sampling và composition phải cùng đúng thì mới suy ra guarantee theo epsilon/delta; không tính epsilon chỉ từ noise multiplier.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Tính gradient g_i từng example, clip L2 norm về C, cộng các gradients, thêm Gaussian noise có độ lệch chuẩn sigma*C rồi chia batch size. Accountant dùng sampling rate, số bước, noise và delta. Record-level và user-level privacy khác nhau. BatchNorm có tương tác giữa examples nên implementation cần tương thích với cơ chế DP; microbatch approximation phải giữ đúng privacy unit.

```math
\tilde g=\frac1B[\sum_i g_i\min(1,C/\|g_i\|_2)+\mathcal N(0,\sigma^2 C^2I)]
```

Noise và clipping đổi utility, đặc biệt với lớp hiếm. Model card cần cấu hình accountant và utility, không chỉ ghi đã bật DP. Lab dưới minh họa cơ chế clipping/noise nhưng không có accountant, nên không tạo certified DP training hay một epsilon hợp lệ.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Privacy-preserving text learning và per-example gradient clipping](../../docs/assets/papers-v2/nlpv2-086.webp)

*Hình gốc · Figure 1 · trang PDF 5. [Mở PDF nguồn](https://arxiv.org/pdf/1607.00133#page=5). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Trong hình code, đọc cả per-example clipping và accountant. Noise được compose qua mọi bước; không thể bỏ qua số bước huấn luyện.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab kiểm tra norm sau clipping và cách nhiễu được thêm vào tổng gradient. Không đưa ra epsilon guarantee.

Chạy: `python examples/nlpv2/086-dp-sgd.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
grads=torch.tensor([[3.,4.],[.1,.2],[-2.,1.]]);C=1.;norm=grads.norm(dim=1,keepdim=True);clipped=grads*(C/norm.clamp_min(1e-8)).clamp(max=1)
noisy=(clipped.sum(0)+.5*C*torch.randn(2))/len(grads)
assert (clipped.norm(dim=1)<=C+1e-6).all()
print('noisyaveragegradient (no accountant):',noisy.tolist())
```

## Câu hỏi và ablation cần tự trả lời

Kiểm tra gradient bằng batch nhỏ tính tay. Sweep C, sigma và sampling, rồi dùng thư viện/accountant đã xác minh để báo epsilon/delta cùng utility theo lớp.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1607.00133)
- [PDF gốc](https://arxiv.org/pdf/1607.00133)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
