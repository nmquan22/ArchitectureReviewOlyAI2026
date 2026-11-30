# Selective state spaces và input-dependent recurrence

> NLPV2 · 057/100 · Sequence architectures and memory

## Vấn đề nghiên cứu

LTI state spaces xử lý mọi token bằng cùng dynamics, khó chọn giữ/xóa tùy content như selective copying. Attention chọn content nhưng cache và compute tăng theo length.

## Vì sao phương pháp tiếp theo xuất hiện?

S4 fixed A,B,C,Δ→Mamba selective SSM có B,C,Δ input-dependent, kết hợp hardware-aware parallel scan. Mất convolution LTI cố định nhưng vẫn có recurrence associative phù hợp scan.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Input projections/gating/local convolution tạo features. B_t,C_t,Δ_t từ current token; A thường parameterized stable negative, ZOH discretization đưa Δ vào Abar/Bbar. Large/small Δ điều chỉnh quên/giữ state; scan updates từng channel-state. Full block có skip D, output gate/projection; toy scan không đại diện fused GPU performance.

```math
\bar A_t=e^{\Delta_tA},\quad \bar B_t=A^{-1}(e^{\Delta_tA}-I)B_t,\quad h_t=\bar A_th_{t-1}+\bar B_tx_t,\ y_t=C_th_t
```

Linear sequence complexity không có nghĩa always faster mọi short length/hardware. Fixed state limits exact retrieval; selective control cải thiện nhưng không tạo unlimited memory. Δ positivity/stability và precision ảnh hưởng scan. Lab scalar selective recurrence ZOH safe expm1.

<!-- OWN_FLOW_START -->
## Sơ đồ cơ chế để đối chiếu

![Sơ đồ giải thích tự vẽ: Selective state spaces và input-dependent recurrence](../../docs/assets/flows-v2/nlpv2-057.svg)

*Sơ đồ giải thích tự vẽ từ cơ chế trong bài. Các nhánh train/inference cần đọc cùng phần mô tả và hình paper phía dưới.*
<!-- OWN_FLOW_END -->

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Selective state spaces và input-dependent recurrence](../../docs/assets/papers-v2/nlpv2-057.webp)

*Hình gốc · Figure 1 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2312.00752#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình selective scan: parameters Δ/B/C thay đổi theo input; A constant không làm toàn system LTI vì các thành phần khác adaptive.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab input-dependent Δ với negative A, chứng minh decay trong(0,1) và finite state.

Chạy: `python examples/nlpv2/057-mamba.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(12);A=-torch.exp(torch.tensor(-.2));delta=F.softplus(x);abar=torch.exp(delta*A);bbar=torch.expm1(delta*A)/A
h=torch.tensor(0.);ys=[]
for t in range(len(x)):h=abar[t]*h+bbar[t]*x[t];ys.append(h)
assert ((abar>0)&(abar<1)).all() and torch.isfinite(torch.stack(ys)).all()
print('selective decay range:',abar.min().item(),abar.max().item())
```

## Câu hỏi và ablation cần tự trả lời

Constant vs selective Δ/B/C ablations; selective copying/induction tasks. Check streaming/chunk outputs match full scan and reset states across docs.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2312.00752)
- [PDF gốc](https://arxiv.org/pdf/2312.00752)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
