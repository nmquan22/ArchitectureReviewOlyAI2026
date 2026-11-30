# Retrieval-enhanced language modeling ở mức chunk

> NLPV2 · 024/100 · Retrieval and knowledge access

## Vấn đề nghiên cứu

Language model chỉ lưu kiến thức trong weights cần compute lớn và cập nhật khó. Retrieval cấp passage cho toàn prompt chưa tối ưu việc lấy evidence lặp lại ở các đoạn trong quá trình language modeling.

## Vì sao phương pháp tiếp theo xuất hiện?

kNN-LM sửa output distribution; RAG dựa truy xuất cho knowledge tasks. RETRO retrieve neighbors cho chunks của sequence từ database cực lớn và cho decoder cross-attend neighbor continuations qua chunked cross-attention, học dự đoán token với external memory.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Corpus chia chunks; frozen retriever encode chunk để tìm nearest neighbors cùng continuation. Neighbor encoder tạo representations; RETRO blocks chèn chunked cross-attention vào autoregressive decoder. Causality được giữ bằng cách retrieval từ previous/current available chunks theo alignment paper, không nhìn future target tokens. Database dedup và contamination control là phần quan trọng protocol.

```math
p(y|x,\mathcal R)=\prod_t p(y_t|y_{<t},\operatorname{Retrieve}(\operatorname{available\ chunks})))
```

Scale database và pretraining cost lớn: không phải baseline train nhỏ dù concept có thể học qua toy model. Retrieved continuation có thể chứa near-duplicate evaluation data; cần report decontamination. Neighbor quality và retrieval latency ảnh hưởng performance. Lab chỉ chunk-neighbor attention interface, không hiện thực causal chunk alignment.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Đoạn trích phương pháp gốc: Retrieval-enhanced language modeling ở mức chunk](../../docs/assets/papers-v2/nlpv2-024.webp)

*Đoạn trích phương pháp gốc · Method excerpt · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2112.04426#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình RETRO architecture: tách frozen retrieval/index, neighbor encoder và decoder chunked cross-attention. Nhìn chunk boundary offset để tránh leakage tương lai.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab neighbor cross-attention cho một query chunk; causal availability của neighbor phải được bảo đảm trước module.

Chạy: `python examples/nlpv2/024-retro.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
chunk=torch.randn(2,8,32);neighbors=torch.randn(2,3,12,32)
mem=neighbors.flatten(1,2);cross=nn.MultiheadAttention(32,4,batch_first=True)
y,w=cross(chunk,mem,mem)
assert y.shape==chunk.shape and w.shape==(2,8,36)
print('chunk-to-neighbor attention:',tuple(w.shape))
```

## Câu hỏi và ablation cần tự trả lời

Freeze LM, thay neighbors random/same-domain/nearest; tách retrieval gain và near-duplicate leakage. Đo sensitivity stale database và latency per generated token/chunk.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2112.04426)
- [PDF gốc](https://arxiv.org/pdf/2112.04426)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
