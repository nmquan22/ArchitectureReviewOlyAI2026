# Segment recurrence và relative positional attention

> NLPV2 · 051/100 · Sequence architectures and memory

## Vấn đề nghiên cứu

Fixed context windows cắt dependencies ở boundaries. Recompute toàn prefix tốn compute, nhưng cache hidden states với absolute position embeddings dễ tạo positional ambiguity khi reuse segments.

## Vì sao phương pháp tiếp theo xuất hiện?

Vanilla Transformer→Transformer-XL segment recurrence và relative positional attention. Cache previous hidden states làm memory keys/values, current segment queries đọc history; stop-gradient tránh backprop vô hạn qua toàn corpus.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Mỗi layer giữ memory từ layer tương ứng trước đó, concatenate với current hidden để tạo K/V. Q chỉ current segment, mask cho phép đọc mọi memory và prefix current. Relative-position decomposition tách content và displacement, không gán cùng absolute position cho tokens khác nhau trong reused memory. Train memory length và eval extended length có thể khác.

```math
\tilde H_\tau=[\operatorname{SG}(H_{\tau-1});H_\tau],\quad Q=H_\tau W_Q,\ K,V=\tilde H_\tau W_{K,V}
```

Stop-gradient truncates credit assignment nhưng vẫn có forward information qua memory; không gọi đây là full BPTT. Cache phải reset ở document boundaries để tránh contamination. Perplexity cần same tokenization/evaluation context protocol. Lab causal mask của segment recurrence.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Segment recurrence và relative positional attention](../../docs/assets/papers-v2/nlpv2-051.webp)

*Hình gốc · Figure 1 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1901.02860#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình train/eval recurrence nối segments và các layer memories. Mũi tên history không đồng nghĩa gradient backprop qua mọi segment.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab current queries đọc memory + causal current, kiểm tra first query không đọc future current positions.

Chạy: `python examples/nlpv2/051-transformer-xl.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
m,l,d=5,4,16;mem=torch.randn(1,m,d).detach();cur=torch.randn(1,l,d);kv=torch.cat([mem,cur],1)
mask=torch.arange(m+l)[None,:]>m+torch.arange(l)[:,None]
a=nn.MultiheadAttention(d,4,batch_first=True);out,w=a(cur,kv,kv,attn_mask=mask)
assert w[0,0,m+1:].abs().sum()==0 and out.shape==cur.shape
print('memory/current attention shape:',tuple(w.shape))
```

## Câu hỏi và ablation cần tự trả lời

Reset vs accidental carry-over giữa docs; vary train/eval memory lengths. Relative vs absolute positions same recurrence để tách two contributions.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1901.02860)
- [PDF gốc](https://arxiv.org/pdf/1901.02860)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
