# Predictive representation trong latent space thay pixel reconstruction

> CVV2 · 007/100 · Representation learning

## Vấn đề nghiên cứu

I-JEPA bỏ dự đoán pixels và dự đoán representation của target regions từ context. Động cơ là tránh dành capacity cho chi tiết không cần để hiểu semantics.

## Vì sao phương pháp tiếp theo xuất hiện?

Pixel autoencoding nhấn texture → latent prediction nhấn representation teacher → mask block context/target tạo bài toán spatial prediction → target encoder EMA ngăn mục tiêu đổi quá nhanh.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Context encoder chỉ nhìn context block; target encoder tạo embedding ở target blocks từ ảnh đầy đủ theo thiết kế. Predictor nhận context embeddings cùng positional target queries, trả vectors ở vị trí cần đoán. Nếu target encoder cũng nhận gradient trực tiếp theo loss này, nghiệm trivial cần được xét lại; stop-gradient/EMA là thành phần của thuật toán.

```math
L=\frac1K\sum_k\frac1{|B_k|}\sum_{i\in B_k}\|P(h_{context},pos_i)-\operatorname{SG}(h_i^{target})\|_1
```

Masking theo block tạo khác biệt với independent token masks: context phải chứa thông tin semantic đủ rộng, target cần đủ lớn để không chỉ nội suy texture. Latent distance thấp chưa chứng minh reasoning; kiểm tra transfer và robustness tới thay đổi low-level pixels.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Predictive representation trong latent space thay pixel reconstruction](../../docs/assets/papers-v2/cvv2-007.webp)

*Hình gốc · Figure 3 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2301.08243#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Tìm ba mạng context encoder, predictor và target encoder. Theo vị trí target: query mang vị trí, không mang pixels thật của vùng bị che.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Cô lập predictor có target-position queries và teacher vectors detach; kiểm tra context gradients tồn tại.

Chạy: `python examples/cvv2/007-ijepa.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
context=torch.randn(2,5,24,requires_grad=True)
queries=nn.Embedding(16,24)(torch.tensor([8,9,10]))[None].expand(2,-1,-1)
read=nn.MultiheadAttention(24,4,batch_first=True)
pred,_=read(queries,context,context,need_weights=False)
target=torch.randn_like(pred).detach()
loss=F.l1_loss(pred,target); loss.backward()
assert context.grad.abs().sum()>0
print('predicted target block',pred.shape)
```

## Câu hỏi và ablation cần tự trả lời

Thay random masks bằng contiguous blocks với cùng masked area. Khi target block quá nhỏ, model có thể giải bằng thông tin nào không mang semantics?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2301.08243)
- [PDF gốc](https://arxiv.org/pdf/2301.08243)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ssl](../../projects/cv-ssl/README.md) và chạy [notebook từng bước](../../projects/cv-ssl/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
