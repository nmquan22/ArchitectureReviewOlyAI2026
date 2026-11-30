# Episodic few-shot recognition và geometry của prototypes

> CVV2 · 011/100 · Learning under distribution shift

## Vấn đề nghiên cứu

Few-shot recognition phải gán nhãn cho classes chưa thấy trong training từ một support set nhỏ. Số output classes thay đổi theo episode; classifier cố định không phải cùng formulation.

## Vì sao phương pháp tiếp theo xuất hiện?

Supervised classifier đóng → nearest-neighbor features cho classes mới → gộp support thành prototype giảm variance → episodic training làm embedding quen với chính quy trình support/query.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Mỗi episode có C classes, K support/class và queries riêng. Encoder dùng chung; prototype là mean support embedding. Query logits là âm khoảng cách tới prototypes. Squared Euclidean distance có liên hệ với classifier tuyến tính nhưng trọng số/head được suy từ support thay vì learned độc lập cho từng new class.

```math
c_k=\frac1{|S_k|}\sum_{(x,y)\in S_k}f(x),\quad p(y=k|q)=\operatorname{softmax}_k(-\|f(q)-c_k\|^2/\tau)
```

Support/query phải tách sample và classes meta-test phải tách meta-train khi protocol yêu cầu novel classes. Episodic accuracy phụ thuộc ways/shots và query distribution. Một prototype không biểu diễn tốt class đa mode; nhiều prototypes hoặc adaptation là các hướng cần đánh giá.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Episodic few-shot recognition và geometry của prototypes](../../docs/assets/papers-v2/cvv2-011.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/1703.05175#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo support branch tới class centroids, rồi xem query được so với tất cả centroids. Prototype labels là local episode labels, không phải một softmax head được giữ từ pretraining.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Cô lập episodic logits và kiểm tra permutation support không đổi prototype. Không dùng label IDs toàn dataset làm output IDs trong episode.

Chạy: `python examples/cvv2/011-protonet.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
support=torch.randn(4,3,16,requires_grad=True); query=torch.randn(6,16)
proto=support.mean(1); logits=-torch.cdist(query,proto).square()
y=torch.tensor([0,1,2,3,0,2]); loss=F.cross_entropy(logits,y)
loss.backward(); assert logits.shape==(6,4)
assert torch.allclose(support[:,[2,0,1]].mean(1),proto)
print('episode logits',logits.shape)
```

## Câu hỏi và ablation cần tự trả lời

So nearest neighbor, prototype mean và multiple prototypes khi support có nhiều views. Giữ meta-test episodes giống nhau để giảm variance so sánh.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1703.05175)
- [PDF gốc](https://arxiv.org/pdf/1703.05175)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-fewshot](../../projects/cv-fewshot/README.md) và chạy [notebook từng bước](../../projects/cv-fewshot/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
