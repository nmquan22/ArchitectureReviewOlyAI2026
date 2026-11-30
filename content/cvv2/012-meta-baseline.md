# Meta-learning hay supervised representation: tách nguồn cải thiện

> CVV2 · 012/100 · Learning under distribution shift

## Vấn đề nghiên cứu

Meta-Baseline đặt vấn đề liệu few-shot gain đến từ meta-learning hay representation được pretrain đủ tốt. Đây là thiết kế so sánh quan trọng trước khi viết optimizer hai vòng.

## Vì sao phương pháp tiếp theo xuất hiện?

Train classifier supervised → bỏ head và dùng nearest-centroid → fine-tune theo episodes để thích nghi metric → kiểm tra gain theo source/target domain thay vì mặc định meta-learning luôn tốt hơn.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Backbone được học classification trước, rồi tiếp tục theo episodic objective. Cosine metric cùng learned scale có thể thay squared distance để kiểm soát logit magnitude. Representation discrimination giữa base classes và adaptation tới novel classes có thể xung đột: nhiều episodic epochs chưa chắc tốt hơn.

```math
z_{qk}=\alpha\cos(f(q),c_k),\quad L_{episode}=CE(z,y_{query})
```

Pretraining data, augment và epoch budget là confounders. So một meta-learner yếu với một encoder pretrained mạnh không đo tác dụng meta-learning. Domain shift cần được giữ riêng với novel-label shift.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Meta-learning hay supervised representation: tách nguồn cải thiện](../../docs/assets/papers-v2/cvv2-012.webp)

*Hình gốc · Figure 1 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2003.04390#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc các giai đoạn training riêng, đặc biệt nơi bỏ classifier head và thay bằng episode metric. Đừng xem bảng few-shot mà bỏ qua backbone pretraining.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Kiểm tra cosine logits và learned temperature; scale tăng làm entropy giảm dù ranking không đổi.

Chạy: `python examples/cvv2/012-meta-baseline.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
q=F.normalize(torch.randn(5,12),dim=-1)
p=F.normalize(torch.randn(3,12),dim=-1)
log_scale=nn.Parameter(torch.tensor(1.))
z=log_scale.exp()*(q@p.T)
loss=F.cross_entropy(z,torch.tensor([0,1,2,1,0])); loss.backward()
assert log_scale.grad is not None
print('scale gradient',log_scale.grad.item())
```

## Câu hỏi và ablation cần tự trả lời

Dùng cùng encoder checkpoint để so no-adaptation và episodic fine-tuning. Gain còn giữ khi đổi dataset domain hay chỉ khi meta-test giống nguồn?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2003.04390)
- [PDF gốc](https://arxiv.org/pdf/2003.04390)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-fewshot](../../projects/cv-fewshot/README.md) và chạy [notebook từng bước](../../projects/cv-fewshot/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
