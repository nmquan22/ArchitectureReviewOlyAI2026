# Consistency models: cùng quỹ đạo, nhiều noise levels

> CVV2 · 077/100 · Generative modeling

## Vấn đề nghiên cứu

Diffusion/flow ODE cần nhiều evaluations để đi từ noise tới data. Muốn một function map mọi point trên cùng trajectory về cùng endpoint, cho one/few-step generation.

## Vì sao phương pháp tiếp theo xuất hiện?

Denoising trajectory integration → consistency models. Self-consistency across noise levels cùng probability-flow trajectory được học bằng distillation từ teacher hoặc consistency training riêng; boundary condition near data giữ identity.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Function fθ(x_t,t) parameterized skip/output coefficients sao cho f(x,ε)=x. Pair nearby trajectory states qua ODE teacher step, dùng EMA target stop-gradient để ép outputs giống nhau. Sampling một bước f(x_T,T); multistep có thể re-noise endpoint estimate rồi apply tiếp. Training variant/teacher resources phải ghi đúng.

```math
f_\theta(x_t,t)\approx f_{\theta^-}(x_s,s),\quad f(x_\epsilon,\epsilon)=x_\epsilon
```

Loss consistency nhỏ có thể collapse nếu thiếu boundary/targets phù hợp; EMA và schedule quan trọng. One-step quality thấp hơn strong many-step model trong nhiều settings; không claim mọi consistency training cần teacher. Lab chỉ boundary parameterization và stop-gradient.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Consistency models: cùng quỹ đạo, nhiều noise levels](../../docs/assets/papers-v2/cvv2-077.webp)

*Hình gốc · Figure 1 · trang PDF 1. [Mở PDF nguồn](https://arxiv.org/pdf/2303.01469#page=1). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình probability-flow trajectory có nhiều x_t cùng map về endpoint. Mũi tên consistency function không phải một Euler velocity update.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab skip/output coefficients thỏa identity tại t=0 và target detach.

Chạy: `python examples/cvv2/077-consistency.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(8,4);net=nn.Linear(5,4)
def f(x,t):
 skip=1/(1+t*t);out=t/(1+t*t).sqrt();return skip*x+out*net(torch.cat([x,t.expand(len(x),1)],-1))
assert torch.equal(f(x,torch.tensor(0.)),x)
y=f(x,torch.tensor(.5));target=f(x+.01*torch.randn_like(x),torch.tensor(.49)).detach();loss=F.mse_loss(y,target);loss.backward()
print('consistency toy loss:',loss.item())
```

## Câu hỏi và ablation cần tự trả lời

Compare teacher-distilled và teacher-free cùng total compute; ablate boundary/EMA. Report1/2/4step metrics và diversity, kiểm tra collapsed output modes.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2303.01469)
- [PDF gốc](https://arxiv.org/pdf/2303.01469)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
