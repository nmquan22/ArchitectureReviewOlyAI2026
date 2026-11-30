# Straightening transport paths và reflow

> CVV2 · 076/100 · Generative modeling

## Vấn đề nghiên cứu

Học velocity với đường nối endpoint có thể tạo flow curves uốn khi các conditional paths giao nhau; ít Euler steps sẽ sai nhiều. Cần giảm curvature để sampling nhanh.

## Vì sao phương pháp tiếp theo xuất hiện?

Linear-interpolation velocity regression → rectified flow, rồi reflow: dùng endpoints được ghép bởi learned flow tạo cặp train mới, học field thẳng hơn. Straight conditional targets ở lần đầu chưa bảo đảm learned trajectories thẳng.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Train v(x_t,t) hồi quy x1−x0 cho initial couplings. Solve ODE từ x0 để lấy generated endpoint x1hat; cặp x0,x1hat có flow-consistent coupling. Re-train trên interpolation của coupling này, lặp nếu cần. Distillation có thể further giảm steps nhưng là công đoạn riêng.

```math
L=\mathbb E\|v((1-t)X_0+tX_1,t)-(X_1-X_0)\|^2,\quad (X_0,X_1)\leftarrow(Z_0,Z_1^{flow})
```

Reflow tạo data từ model nên errors/bias cũng truyền sang coupling; thêm rounds tốn ODE generation cost. “One-step” quality phải báo distillation/reflow resources. Straightness, transport cost và marginal sample quality là các tiêu chí khác nhau. Lab so Euler paths bằng field analytic đơn giản.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Straightening transport paths và reflow](../../docs/assets/papers-v2/cvv2-076.webp)

*Hình gốc · Figure 2 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2209.03003#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Figure2 linear interpolation vs rectified paths và reflow, theo endpoint couplings. Không suy mỗi đường thẳng nối random data pair sẽ thành ODE trajectory riêng.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab constant velocity có one-step exact endpoint; tương phản curved field cần nhiều steps. Đây là geometry sanity check.

Chạy: `python examples/cvv2/076-rectified-flow.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.tensor([0.,0.]);v=torch.tensor([2.,1.]);endpoint=x+v
z=x.clone()
for _ in range(10):z=z+.1*v
assert torch.allclose(z,endpoint,atol=1e-6)
print('straight constant field one/many-step equal:',endpoint.tolist())
```

## Câu hỏi và ablation cần tự trả lời

Measure average velocity variation dọc trajectory trước/sau reflow; include cost tạo pairs. Fixed sample budget, compare Euler/Heun và reflow rounds.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2209.03003)
- [PDF gốc](https://arxiv.org/pdf/2209.03003)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.
