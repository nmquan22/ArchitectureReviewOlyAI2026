# Multiresolution hash encoding và spatial interpolation

> CVV2 · 066/100 · 3D geometry and reconstruction

## Vấn đề nghiên cứu

NeRF MLP phải encode high-frequency scene detail trong weights, train chậm do mỗi sample nhiều dense layers. Grid features nhanh hơn nhưng dense multiresolution grids tốn memory.

## Vì sao phương pháp tiếp theo xuất hiện?

Fourier positional encoding → Instant-NGP multiresolution hash encoding. Nhiều grid resolutions lưu trainable feature vectors; hash collisions chia sẻ table budget, interpolate local vertices rồi concat features cho MLP nhỏ.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Tại mỗi level, tọa độ scaled vào grid; integer corner indices hash vào table, trilinear interpolate8 corner embeddings. Levels coarse giữ structure, levels fine giữ detail. Train updates local table entries và MLP. Occupancy-grid skipping cùng fused CUDA kernels là phần tốc độ hệ thống, không chỉ hash formula.

```math
\gamma(x)=[\operatorname{Interp}(T_l[\operatorname{hash}(\lfloor N_lx\rfloor+v)])]_{l=1}^{L}
```

Hash collisions không “không mất thông tin”; optimization học feature sharing và nhiều scales giảm ambiguity. Python toy không có cùng speedup CUDA. Memory phụ thuộc levels/table size/features, scene normalization cần bounded domain. Quality/time phải cùng rendering sampling budget.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Multiresolution hash encoding và spatial interpolation](../../docs/assets/papers-v2/cvv2-066.webp)

*Hình gốc · Fig. 3 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2201.05989#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình grid hierarchy, hash lookup, interpolation và MLP. Chú ý grid resolutions khác table capacity: fine grids không được cấp dense memory toàn bộ.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab2D bilinear hashed grid một level, gradient về table;3D thay4corners bằng8.

Chạy: `python examples/cvv2/066-instant-ngp.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
table=nn.Embedding(31,4);x=torch.tensor([[.23,.71],[.8,.1]])*8;base=x.floor().long();frac=x-base
out=0
for a,b in [(0,0),(0,1),(1,0),(1,1)]:
 coord=base+torch.tensor([a,b]);idx=(coord[:,0]*17^coord[:,1]*29)%31
 w=(frac[:,0] if a else 1-frac[:,0])*(frac[:,1] if b else 1-frac[:,1]);out=out+w[:,None]*table(idx)
out.sum().backward();assert table.weight.grad is not None
print('hashed encoding:',tuple(out.shape))
```

## Câu hỏi và ablation cần tự trả lời

Sweep table capacity để đo collision-quality; so hash với dense grid tại cùng total parameters. Tách acceleration do encoding, occupancy skipping và fused kernels.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2201.05989)
- [PDF gốc](https://arxiv.org/pdf/2201.05989)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
