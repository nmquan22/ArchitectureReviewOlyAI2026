# Mass knowledge editing và interactions giữa nhiều updates

> NLPV2 · 100/100 · Language science and grounded evaluation

## Vấn đề nghiên cứu

Chỉnh một fact có thể gây tác dụng cục bộ, còn sửa hàng nghìn facts cùng lúc dễ tạo interference và làm hỏng associations khác. Chỉ đo edit accuracy có thể bỏ qua suy giảm hành vi.

## Vì sao phương pháp tiếp theo xuất hiện?

MEMIT mở rộng hướng ROME single-edit sang batched multi-layer updates. Desired residual được phân phối qua nhiều MLP layers, với covariance của keys cũ để hạn chế phá associations đã có; không chỉ cộng độc lập nhiều rank-one edits.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Lấy keys từ subject representations tại những layers được chọn, tối ưu desired value/target representations, rồi giải weight update theo key matrix và covariance. Cập nhật layers tuần tự, chia residual còn lại cho các layers phía sau theo procedure. Công thức dưới là lõi regularized least-squares; full method còn key extraction, scaling và multi-layer scheduling.

```math
\Delta W=R K^T(C+KK^T)^{-1}
```

Edit efficacy chưa bảo đảm consistency giữa related facts. Cần paraphrase generalization, neighborhood specificity, unrelated tasks và độ suy giảm khi edit count tăng. Regularization giảm off-key drift nhưng có thể làm edit không đủ mạnh. Không suy fact được lưu độc lập chỉ từ việc sửa được nhiều facts.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Mass knowledge editing và interactions giữa nhiều updates](../../docs/assets/papers-v2/nlpv2-100.webp)

*Hình gốc · Figure 1 · trang PDF 1. [Mở PDF nguồn](https://arxiv.org/pdf/2210.07229#page=1). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình MEMIT so với ROME cho thấy layers/keys được cập nhật. Đọc cùng evaluation về efficacy, generalization và specificity thay vì chỉ số facts edited.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab batched linear associative-memory update, đo residual trên edited keys và drift trên keys khác; không chỉnh pretrained LLM.

Chạy: `python examples/nlpv2/100-memit.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
d,o,n=12,8,4;W=torch.randn(o,d);K=torch.randn(d,n);target=torch.randn(o,n);R=target-W@K;C=2*torch.eye(d)
delta=torch.linalg.solve(C+K@K.T,K@R.T).T;before=(W@K-target).square().mean();after=((W+delta)@K-target).square().mean()
assert after<before
other=torch.randn(d,10);drift=(delta@other).square().mean()
print('editMSE before/after;offkeydrift:',before.item(),after.item(),drift.item())
```

## Câu hỏi và ablation cần tự trả lời

Sweep số edits và regularization; test paraphrases, related/unrelated facts và tasks khác. So sequential/batched cùng fact set, log interference và khả năng undo.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2210.07229)
- [PDF gốc](https://arxiv.org/pdf/2210.07229)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
