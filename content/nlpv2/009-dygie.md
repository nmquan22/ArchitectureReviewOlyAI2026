# Document-level joint extraction với dynamic span graphs

> NLPV2 · 009/100 · Syntax, semantics and discourse

## Vấn đề nghiên cứu

DyGIE++ dùng span graph chung cho entities, relations và events xuyên câu. Khác multi-head classifier dùng cùng encoder rồi tách hoàn toàn, predictions có thể quay lại refine span representation.

## Vì sao phương pháp tiếp theo xuất hiện?

Independent task heads → shared span candidates → propagate coreference/relation evidence trên span graph → score downstream tasks bằng refined spans và local context.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Span enumeration và pruning tạo nodes. Predicted soft links cho phép message passing; coreference có thể truyền entity identity từ mention rõ ở câu khác tới mention mơ hồ. Event arguments liên hệ trigger–entity, relations liên hệ entity pairs. Joint training không tự bảo đảm mọi outputs nhất quán, vì decoder và supervision vẫn task-specific.

```math
g_i^\prime=\operatorname{Gate}(g_i,\sum_j A_{ij}Wg_j),\quad L=\lambda_eL_{entity}+\lambda_rL_{relation}+\lambda_vL_{event}
```

Span candidates tạo bottleneck recall và graph edges có thể sai. Cross-sentence gain phải được đo theo distance; overallF1 có thể do encoder/context window. Không đưa gold coreference edges vào test khi pipeline yêu cầu predicted links.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Document-level joint extraction với dynamic span graphs](../../docs/assets/papers-v2/nlpv2-009.webp)

*Hình gốc · Figure 1 · trang PDF 1. [Mở PDF nguồn](https://arxiv.org/pdf/1909.03546#page=1). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Nhìn graph propagation nằm giữa span enumeration và task scoring. Xác định node là span, không phải mỗi token hoặc sentence.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab chứng minh message passing có thể chuyển thông tin từ một mention sang mention xa, đồng thời dùng residual gate thay ghi đè toàn bộ.

Chạy: `python examples/nlpv2/009-dygie.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
g=torch.randn(4,16); adjacency=torch.tensor([[0.,0.,0.,1.],[0.,0.,0.,0.],[0.,0.,0.,0.],[1.,0.,0.,0.]])
msg=adjacency@g; gate=nn.Linear(32,16)(torch.cat([g,msg],-1)).sigmoid()
updated=gate*g+(1-gate)*msg
assert updated.shape==g.shape
(updated.square().mean()).backward(); print('linked mentions',adjacency.nonzero().tolist())
```

## Câu hỏi và ablation cần tự trả lời

Tắt cross-sentence edges trong khi giữ context encoder. Nếu gold-link ablation tăng mạnh còn predicted-link không tăng, cần cải thiện phần nào?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1909.03546)
- [PDF gốc](https://arxiv.org/pdf/1909.03546)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-relation](../../projects/nlp-relation/README.md) và chạy [notebook từng bước](../../projects/nlp-relation/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
