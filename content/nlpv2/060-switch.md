# Sparse mixture-of-experts: routing, capacity và load balance

> NLPV2 · 060/100 · Sequence architectures and memory

## Vấn đề nghiên cứu

Dense FFN tăng parameter count đồng thời tăng FLOPs cho mọi token. Sparse experts có thể tăng capacity mà mỗi token chỉ activate ít parameters, nhưng routing mất cân bằng dễ làm experts chết hoặc overflow.

## Vì sao phương pháp tiếp theo xuất hiện?

Dense FFN→MoE top-k→Switch top1 routing đơn giản hóa communication và expert computation. Router chọn một expert/token, auxiliary load-balancing objective khuyến khích phân phối workload; capacity factor giới hạn buffer và gây dropped tokens nếu overload.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Router softmax p_i(x), top1 index dispatch tokens. Expert FFN xử lý selected tokens, output nhân routing probability theo design. Load term uses fraction tokens f_i và mean router probability P_i, gradients qua probabilities chứ counts top1 không differentiable. Distributed all-to-all communication là cost thực; bfloat16 stability/router precision được paper nhấn mạnh.

```math
L_{aux}=\alpha N\sum_i f_iP_i,\quad f_i=\frac1T\sum_x\mathbf1[\arg\max p(x)=i],\quad P_i=\frac1T\sum_xp_i(x)
```

Active FLOPs thấp không có nghĩa model fits memory nhỏ vì expert weights vẫn lưu. Capacity/drop policy ảnh hưởng output/train dynamics; report routing balance và overflow rate. Pretraining scale gains không tự transfer small-data tasks. Lab routing+load loss no capacity enforcement.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Sparse mixture-of-experts: routing, capacity và load balance](../../docs/assets/papers-v2/nlpv2-060.webp)

*Hình gốc · Figure 2 · trang PDF 5. [Mở PDF nguồn](https://arxiv.org/pdf/2101.03961#page=5). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình Switch FFN token→router→single expert, còn attention vẫn dense. Không hiểu top1 là toàn model chỉ có một expert active cho mọi token.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab top1 routes và auxiliary loss, verify gradients router even counts detached.

Chạy: `python examples/nlpv2/060-switch.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(20,16);router=nn.Linear(16,4);p=router(x).softmax(-1);idx=p.argmax(-1);f=F.one_hot(idx,4).float().mean(0).detach();P=p.mean(0)
aux=4*(f*P).sum();aux.backward()
assert router.weight.grad is not None
print('expert loads / balance loss:',f.tolist(),aux.item())
```

## Câu hỏi và ablation cần tự trả lời

Compare dense vs Switch same active FLOPs AND total parameters; capacity/drop sweep. Log expert entropy/load over training, test domain-specific expert collapse.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2101.03961)
- [PDF gốc](https://arxiv.org/pdf/2101.03961)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
