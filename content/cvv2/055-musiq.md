# No-reference image quality với multi-scale representation

> CVV2 · 055/100 · Computational photography and perception

## Vấn đề nghiên cứu

No-reference image quality assessment không có pristine reference và ảnh input có aspect ratios/resolutions khác nhau. Resize mọi ảnh về224 có thể xóa artifacts cần chấm.

## Vì sao phương pháp tiếp theo xuất hiện?

CNN IQA patch averaging bỏ global composition. MUSIQ dùng multi-scale patches, spatial hash embeddings và scale embeddings trong transformer để đọc local distortions cùng global context mà không ép ảnh về một tỉ lệ duy nhất.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Tokenize ảnh ở nhiều scales, giữ aspect ratio; các patch embeddings có scale ID và hashed2D spatial positions. Transformer tổng hợp bằng quality token/head để dự đoán score/distribution. MOS là subjective annotation; distribution targets có thể dùng EMD thay chỉ MSE một số.

```math
z_{s,p}=E(x_{s,p})+e_s+h(\operatorname{pos}_{s,p}),\quad \hat q=g(\operatorname{Transformer}(z))
```

SRCC đo ranking, PLCC cần protocol nonlinear mapping và split đúng theo source image để tránh content leakage. MOS khác domains/crowd groups không nằm chung scale tự nhiên. Patch count cap và padding mask ảnh hưởng cost/coverage; multi-scale tokenization không miễn phí.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: No-reference image quality với multi-scale representation](../../docs/assets/papers-v2/cvv2-055.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2108.05997#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo multi-scale patch embedding, spatial/scale embeddings và transformer quality output. Khác resize một ảnh rồi coi mỗi scale là data augmentation độc lập.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab scale embeddings và attention pooling với padding mask; chưa tái tạo MUSIQ positional hashing.

Chạy: `python examples/cvv2/055-musiq.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(2,10,24);scale=nn.Embedding(3,24);ids=torch.tensor([0]*5+[1]*3+[2]*2)
x=x+scale(ids)[None];q=nn.Parameter(torch.randn(2,1,24))
mask=torch.tensor([[False]*10,[False]*7+[True]*3])
a=nn.MultiheadAttention(24,4,batch_first=True)
y,w=a(q,x,x,key_padding_mask=mask)
assert w[1,0,7:].abs().sum()==0
print('quality pooled features:',tuple(y.shape))
```

## Câu hỏi và ablation cần tự trả lời

Split theo content, không theo distorted copies; so single/multi-scale tại cùng token budget. Tách blur/noise/compression/composition quality để hiểu head học gì.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2108.05997)
- [PDF gốc](https://arxiv.org/pdf/2108.05997)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-quality](../../projects/cv-quality/README.md) và chạy [notebook từng bước](../../projects/cv-quality/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
