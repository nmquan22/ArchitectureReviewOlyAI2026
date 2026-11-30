# Industrial anomaly detection với patch memory và coreset

> CVV2 · 091/100 · Scientific and structured vision

## Vấn đề nghiên cứu

Industrial anomaly detection thường chỉ có ảnh normal khi train; classifier defect classes không thể học mọi lỗi chưa xuất hiện. Anomaly localization cần phát hiện patch khác thường và giữ false positives thấp.

## Vì sao phương pháp tiếp theo xuất hiện?

Pixel reconstruction→pretrained feature-space nearest neighbors. PatchCore giữ memory bank normal patch features, giảm bank bằng coreset selection để phủ normal manifold. Không cần học classifier defect labels; pretrained representation vẫn là external knowledge.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Extract intermediate CNN features ở nhiều scales, align spatial grids và local aggregation. Training lưu patch embeddings rồi k-center-like greedy coreset chọn subset đại diện. Test mỗi patch tìm nearest distance tới memory bank, map spatially ra anomaly map; image score có reweighting theo neighborhood trong full method. Coreset không phải random subset cùng kích thước, vì mục tiêu coverage khác.

```math
M^*=\arg\min_{M\subset M_{all}}\max_{x\in M_{all}}\min_{m\in M}\|x-m\|_2,\quad s(x)=\min_{m\in M^*}\|x-m\|_2
```

Semantics/pretraining mismatch có thể làm anomaly nhỏ bị feature invariant bỏ qua. Memory/index size và nearest-neighbor latency cần báo. AUROC có thể đẹp với class imbalance nhưng threshold false-positive rate mới quan trọng deployment; report pixel/image AUROC và region metrics. Normal bank contaminated làm defects được coi normal.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Industrial anomaly detection với patch memory và coreset](../../docs/assets/papers-v2/cvv2-091.webp)

*Hình gốc · Figure 2 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2106.08265#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình training memory bank/coreset bên trái và test nearest-neighbor anomaly map bên phải. Không có gradient train defect classifier trong pipeline này.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab greedy farthest-point coreset và distance anomaly score, không gồm CNN/exact full image reweighting.

Chạy: `python examples/cvv2/091-patchcore.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(100,8);chosen=[0];dist=torch.cdist(x,x[[0]]).squeeze(1)
for _ in range(9):
 j=int(dist.argmax());chosen.append(j);dist=torch.minimum(dist,torch.cdist(x,x[[j]]).squeeze(1))
query=torch.randn(5,8);scores=torch.cdist(query,x[chosen]).min(1).values
assert len(set(chosen))==10
print('coreset coverage radius / scores:',dist.max().item(),scores.tolist())
```

## Câu hỏi và ablation cần tự trả lời

Sweep coreset fraction, compare random subset same memory; measure rare-normal false positives. Add few abnormal patches to bank để stress contamination.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2106.08265)
- [PDF gốc](https://arxiv.org/pdf/2106.08265)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-anomaly](../../projects/cv-anomaly/README.md) và chạy [notebook từng bước](../../projects/cv-anomaly/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
