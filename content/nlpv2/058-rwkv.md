# Receptance-weighted recurrence và time-mixing language models

> NLPV2 · 058/100 · Sequence architectures and memory

## Vấn đề nghiên cứu

Cần language model train parallel như Transformer nhưng inference recurrent fixed-state. Exponential weighted key-value aggregation là một đường khác SSM/attention chuẩn.

## Vì sao phương pháp tiếp theo xuất hiện?

RNN gating + attention-like weighted values→RWKV (đọc cơ chế RWKV-4 trong paper). Time mixing trộn token hiện tại/trước, WKV tích lũy exponentially decayed weighted values; channel mixing là gated feedforward. Các versions sau thay đổi operator nên không trộn formulas.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Keys/values/receptance từ time-mixed inputs. WKV là normalized sum exp(key)·value với time-decay và current-token bonus; sigmoid receptance gate output. Stable recurrence giữ numerator/denominator và max-log scale thay vì exponentials dễ overflow. Training có custom parallel kernels, inference update states constant theo sequence length.

```math
wkv_t=\frac{\sum_{i<t}e^{-(t-1-i)w+k_i}v_i+e^{u+k_t}v_t}{\sum_{i<t}e^{-(t-1-i)w+k_i}+e^{u+k_t}}
```

Channel-wise exponential memory khác token-to-token full attention; content retrieval capacity hạn chế. Stable computation là bắt buộc khi keys lớn/long text. State reset/pre-fill/generation phải consistent. Lab giản lược bonus u=0 và scalar WKV moderate keys, không production stability kernel.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Receptance-weighted recurrence và time-mixing language models](../../docs/assets/papers-v2/nlpv2-058.webp)

*Hình gốc · Figure 3 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2305.13048#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình time-mix và channel-mix trong block, tách receptance gate với WKV aggregation. Không đọc decay như softmax over stored KV cache.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab normalized exponentially decayed key-value accumulation và explicit history equivalence.

Chạy: `python examples/nlpv2/058-rwkv.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
k=torch.randn(8)*.2;v=torch.randn(8);decay=.8;num=torch.tensor(0.);den=torch.tensor(0.)
for t in range(8):num=decay*num+k[t].exp()*v[t];den=decay*den+k[t].exp()
w=decay**torch.arange(7,-1,-1)*k.exp();explicit=(w*v).sum()/w.sum()
assert torch.allclose(num/den,explicit,atol=1e-6)
print('recurrent normalized WKV:',float(num/den))
```

## Câu hỏi và ablation cần tự trả lời

Long context numeric stability tests; compare recurrent/full outputs. Evaluate rare-key retrieval vs local language modeling, vary decay time scales.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2305.13048)
- [PDF gốc](https://arxiv.org/pdf/2305.13048)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
