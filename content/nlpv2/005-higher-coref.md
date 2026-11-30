# Higher-order coreference qua iterative span refinement

> NLPV2 · 005/100 · Syntax, semantics and discourse

## Vấn đề nghiên cứu

Local antecedent scores bỏ qua evidence từ các mentions đã liên kết. Higher-order coreference dùng soft antecedent distributions để refine span states qua nhiều bước.

## Vì sao phương pháp tiếp theo xuất hiện?

Pair scoring một lần → message passing từ antecedent candidates → gate giữa span cũ và expected antecedent state → coarse-to-fine pruning giảm số expensive pairs.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Coarse score rẻ chọn top antecedents theo similarity; fine score dùng richer pair features. Expected antecedent embedding là weighted sum theo probability links, không hard argmax sớm. Gate giúp không ghi đè span bằng noisy message. Lặp nhiều lần có thể truyền document context nhưng cũng khuếch đại coreference sai.

```math
a_i=\sum_jp(j|i)g_j,\quad f_i=\sigma(W[g_i;a_i]),\quad g_i^\prime=f_i\odot g_i+(1-f_i)\odot a_i
```

Candidates bị prune trước refinement không thể được “suy luận” trở lại. O(M²) pair cost vẫn là bottleneck nếu coarse stage không hiệu quả. Thêm iterations cần đo gain theo mention distance, không chỉ overall score.

<!-- OWN_FLOW_START -->
## Sơ đồ cơ chế để đối chiếu

![Sơ đồ giải thích tự vẽ: Higher-order coreference qua iterative span refinement](../../docs/assets/flows-v2/nlpv2-005.svg)

*Sơ đồ giải thích tự vẽ từ cơ chế trong bài. Các nhánh train/inference cần đọc cùng phần mô tả và hình paper phía dưới.*
<!-- OWN_FLOW_END -->

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Higher-order coreference qua iterative span refinement](../../docs/assets/papers-v2/nlpv2-005.webp)

*Hình gốc · Figure 1 · trang PDF 1. [Mở PDF nguồn](https://arxiv.org/pdf/1804.05392#page=1). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc phần coarse/fine và refinement như hai cơ chế riêng: một giảm search cost, một đổi representation. Chúng không phải hai tên cho cùng attention layer.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Cô lập soft message và learned gate trên một antecedent neighborhood.

Chạy: `python examples/nlpv2/005-higher-coref.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
g=torch.randn(5,16); pair=torch.randn(5,5)
mask=torch.triu(torch.ones(5,5,dtype=torch.bool),diagonal=0)
# Dummy column bảo đảm mention đầu tiên không có softmax toàn masked.
z=torch.cat([torch.zeros(5,1),pair.masked_fill(mask,-1e9)],1)
p=z.softmax(-1); values=torch.cat([torch.zeros(1,16),g],0)
a=p@values; gate=nn.Linear(32,16)(torch.cat([g,a],-1)).sigmoid()
ref=gate*g+(1-gate)*a
assert torch.isfinite(ref).all();print(ref.shape)
```

## Câu hỏi và ablation cần tự trả lời

Nếu antecedent distribution quá đều, expected state có thể mất identity thế nào? So1/2/3steps trên long-distance mentions.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1804.05392)
- [PDF gốc](https://arxiv.org/pdf/1804.05392)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-coreference](../../projects/nlp-coreference/README.md) và chạy [notebook từng bước](../../projects/nlp-coreference/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
