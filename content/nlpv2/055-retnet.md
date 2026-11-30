# Retention: parallel training và recurrent inference

> NLPV2 · 055/100 · Sequence architectures and memory

## Vấn đề nghiên cứu

Transformer train parallel nhưng decode cache tăng theo sequence; RNN decode state fixed nhưng training tuần tự. Cần operator có parallel và recurrent forms tương đương.

## Vì sao phương pháp tiếp theo xuất hiện?

Linear attention với decays→RetNet retention có exponential decay, multi-scale heads và gated normalization. Cùng retention operator có parallel, recurrent và chunkwise recurrent forms; đây là algebraic duality, không phải ba models khác nhau.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Retention matrix D_nm=γ^(n−m) khi n≥m, nhân QKᵀ rồi V. Recurrent state S_t=γS_{t−1}+k_tᵀv_t, output q_t S_t. Position phases, group norm và gates trong full RetNet bổ sung operator. Nhiều γ theo heads tạo memory horizons khác nhau; normalized full blocks cần cẩn thận khi so exact toy equivalence.

```math
Y=(QK^T\odot D)V,\quad S_t=\gamma S_{t-1}+k_t^Tv_t,\quad y_t=q_tS_t
```

Fixed-size state không giữ exact arbitrary past như KV cache; memory capacity bottleneck theo d². Numerical scaling và long-sequence decay cần handling. Không gọi “successor” từ title là fact mọi task đều hơn Transformer. Lab exact equivalence core retention without normalization/phases.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Retention: parallel training và recurrent inference](../../docs/assets/papers-v2/nlpv2-055.webp)

*Hình gốc · Figure 3 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2307.08621#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Figure3 parallel vs recurrent forms: decay matrix ở parallel tương ứng state multiplication ở recurrent. GroupNorm/gating nằm ngoài core equation.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab parallel vs recurrent retention trên cùng QKV, invariant sai số nhỏ.

Chạy: `python examples/nlpv2/055-retnet.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
l,d=9,8;q=torch.randn(l,d);k=torch.randn(l,d);v=torch.randn(l,5);gamma=.9
idx=torch.arange(l);D=torch.where(idx[:,None]>=idx[None,:],gamma**(idx[:,None]-idx[None,:]),0.)
parallel=((q@k.T)*D)@v;S=torch.zeros(d,5);ys=[]
for t in range(l):S=gamma*S+torch.outer(k[t],v[t]);ys.append(q[t]@S)
recurrent=torch.stack(ys);assert torch.allclose(parallel,recurrent,atol=3e-6)
print('retention duality error:',(parallel-recurrent).abs().max().item())
```

## Câu hỏi và ablation cần tự trả lời

Implement chunkwise and compare exact outputs; vary γ để đo effective horizon. Test associative recall và inference memory theo length, không chỉ perplexity.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2307.08621)
- [PDF gốc](https://arxiv.org/pdf/2307.08621)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
