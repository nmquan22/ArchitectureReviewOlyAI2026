# Long-term language memory và learned compression

> NLPV2 · 052/100 · Sequence architectures and memory

## Vấn đề nghiên cứu

Transformer-XL memory giữ recent states; cửa sổ fixed vẫn quên thông tin xa. Lưu toàn history làm attention và memory tăng không giới hạn.

## Vì sao phương pháp tiếp theo xuất hiện?

Segment memory→Compressive Transformer thêm compressed memory cho states cũ. Khi recent memory tràn, nén thay vì xóa; attention đọc cả compressed và uncompressed histories, auxiliary loss khuyến khích giữ thông tin hữu ích.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

FIFO recent memory m, compressed memory c. Compression có thể average/conv pooling hoặc learned module; compressed timestamps có relative positions riêng. Attention-reconstruction objective so attention outputs khi dùng original vs compressed memory, thường stop gradient qua target/history để ổn định. Compression không bảo đảm giữ mọi detail, nhất là exact strings.

```math
M_c\leftarrow[M_c;\operatorname{Compress}(M_{old})],\quad L_{aux}=\|\operatorname{Attn}(Q,M_{old})-\operatorname{Attn}(Q,\hat M_{old})\|^2
```

Exact-match recall của rare keys có thể mất dù perplexity tốt. Auxiliary compression compute và memory refresh phải tính cost. Compressed tokens đại diện khoảng thời gian, relative positions không đơn giản same as single token. Lab pooling compression minh họa information loss, không full attention reconstruction.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Long-term language memory và learned compression](../../docs/assets/papers-v2/nlpv2-052.webp)

*Hình gốc · Figure 1 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1911.05507#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình compressed-memory và recent-memory ở hai vùng timeline. Theo trạng thái nào bị nén khi FIFO đầy, không nghĩ mọi tokens đều đi vào cùng pooled vector.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab average compression xóa permutation nội nhóm, cho thấy bottleneck mất exact order.

Chạy: `python examples/nlpv2/052-compressive.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(1,8,16);c=x.reshape(1,2,4,16).mean(2);shuffled=x.reshape(1,2,4,16)[:,:,torch.tensor([2,0,3,1])].mean(2)
assert torch.allclose(c,shuffled,atol=1e-6) and c.shape==(1,2,16)
print('compressed memory:',tuple(c.shape),'within-block order lost')
```

## Câu hỏi và ablation cần tự trả lời

Perplexity vs needle/key exact recall, vary compression ratio. So reconstruction in hidden space và attention-output space, include auxiliary training cost.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1911.05507)
- [PDF gốc](https://arxiv.org/pdf/1911.05507)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
