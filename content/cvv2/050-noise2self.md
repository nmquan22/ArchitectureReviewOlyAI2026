# Blind-spot denoising và conditional independence

> CVV2 · 050/100 · Restoration and inverse imaging

## Vấn đề nghiên cứu

Khi chỉ có một noisy measurement mỗi scene, không thể tạo independent noisy target pair trực tiếp. Cần ngăn network copy noise của chính pixel được supervise.

## Vì sao phương pháp tiếp theo xuất hiện?

Noise2Noise cần repeated observations. Noise2Self dùng J-invariance: dự đoán subset J chỉ từ phần còn lại, và đo loss trên noisy J. Conditional-independent noise giúp self-supervised risk khác clean risk một hằng số.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Chia dimensions thành partitions J; mask/replace x_J trước forward, loss chỉ ở J. Predictor không được tiếp cận original x_J qua skip, normalization hay leakage context. Blind-spot architecture hoặc masking training đều có thể thực hiện invariant, nhưng inference averaging/masking strategy cần mô tả rõ.

```math
\mathbb E\|f_J(x_{J^c})-x_J\|^2=\mathbb E\|f_J(x_{J^c})-s_J\|^2+\mathbb E\|n_J\|^2
```

Spatially correlated noise phá independence; Bayer/demosaicing có thể tạo correlations dù raw sensor gần độc lập. Mask quá nhiều làm mất context, mask quá ít cho gradient thưa. Best achievable conditional expectation có thể làm mất unpredictable fine details. Lab chứng minh masked-pixel loss và không đưa target vào predictor.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Blind-spot denoising và conditional independence](../../docs/assets/papers-v2/cvv2-050.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/1901.11365#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình independence theo dimensions và các modality minh họa J-invariance là nguyên tắc thống kê, không chỉ mask ngẫu nhiên pixel ảnh.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab masked convolution denoising step; replacement là hằng0 toy, không phải robust masking policy cho mọi dữ liệu.

Chạy: `python examples/cvv2/050-noise2self.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(1,1,12,12);mask=torch.rand_like(x)<.15
inp=x.masked_fill(mask,0);model=nn.Conv2d(1,1,3,padding=1)
pred=model(inp);loss=(pred[mask]-x[mask]).square().mean();loss.backward()
assert torch.equal(inp[mask],torch.zeros_like(inp[mask]))
print('supervised masked pixels:',int(mask.sum()),'loss',loss.item())
```

## Câu hỏi và ablation cần tự trả lời

So independent Gaussian với correlated noise cùng variance; kiểm tra target leakage qua skip. Nếu mask pattern cố định cho mọi ảnh thì có bias vị trí nào?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1901.11365)
- [PDF gốc](https://arxiv.org/pdf/1901.11365)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-restoration](../../projects/cv-restoration/README.md) và chạy [notebook từng bước](../../projects/cv-restoration/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
