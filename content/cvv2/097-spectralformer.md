# Hyperspectral representation: spectral neighborhoods và cross-layer fusion

> CVV2 · 097/100 · Scientific and structured vision

## Vấn đề nghiên cứu

Hyperspectral pixels có hàng trăm bands tương quan mạnh; xem mỗi band như RGB channel bỏ spectral ordering và local spectral signatures. Labels thường ít, spatial neighboring pixels gây leakage.

## Vì sao phương pháp tiếp theo xuất hiện?

1D/3D CNN→SpectralFormer group-wise spectral embeddings và cross-layer adaptive fusion trong Transformer. Attention học nonlocal spectral dependencies trong khi local band groups bảo tồn signatures, fusion giữ information qua layers.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Spectral bands thành overlapping/local groups, linear projection tạo tokens với spectral positions. Transformer layers aggregate spectral context; adaptive fusion kết hợp shallow/deep features. Spatial patch variants cần tách khỏi pixel-wise setting; same center pixel với large surrounding patch có extra context/resource. Sensor band positions/wavelengths khác cần alignment.

```math
z_i=W[b_{i-r},..,b_i,..,b_{i+r}]+e_i,\quad H^{l+1}=\operatorname{Fuse}(\operatorname{Block}(H^l),H^{l-k})
```

Random pixel splits trên một scene thường có spatial overlap; region-disjoint test khó và thực tế hơn. Overall accuracy bị majority classes, cần AA/kappa/per-class recall. Bad/water-absorption bands và normalization phải fit train only. Lab overlapping spectral groups via unfold.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Hyperspectral representation: spectral neighborhoods và cross-layer fusion](../../docs/assets/papers-v2/cvv2-097.webp)

*Hình gốc · Fig. 3 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2107.02988#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình GSE group-wise embeddings và cross-layer fusion; spectral token positions biểu diễn band order, không image patch positions thông thường.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab band-group embeddings giữ spectral order, không full SpectralFormer fusion.

Chạy: `python examples/cvv2/097-spectralformer.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
spectrum=torch.randn(5,40);groups=spectrum.unfold(-1,5,1);tokens=nn.Linear(5,16)(groups)
assert tokens.shape==(5,36,16)
print('spectral group tokens:',tuple(tokens.shape))
```

## Câu hỏi và ablation cần tự trả lời

Random vs spatially disjoint split; remove group embeddings/fusion separately. Shift/remove bands to test sensor robustness; report per-class results and patch overlap.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2107.02988)
- [PDF gốc](https://arxiv.org/pdf/2107.02988)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-classification](../../projects/cv-classification/README.md) và chạy [notebook từng bước](../../projects/cv-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
