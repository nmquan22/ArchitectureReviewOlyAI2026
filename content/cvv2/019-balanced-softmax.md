# Long-tailed recognition: prior correction và balanced softmax

> CVV2 · 019/100 · Learning under distribution shift

## Vấn đề nghiên cứu

Long-tail learning có thể gây prior bias ngay trong classifier objective. Balanced Softmax sửa normalization theo class counts, khác chỉ nhân CE bằng inverse frequency.

## Vì sao phương pháp tiếp theo xuất hiện?

Empirical CE theo train prior → reweight samples làm gradient variance cao → đưa class counts vào softmax denominator → đánh giá dưới test prior được giả định rõ.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Training logits được cộng log(n_c) trước CE trong một implementation của Balanced Softmax. Count correction ảnh hưởng cạnh tranh giữa mọi classes qua denominator. Logit adjustment khi inference có dấu/phạm vi khác tùy derivation; đừng tráo hai recipe chỉ vì cùng xuất hiện log prior.

```math
p_{bal}(y=c|x)=\frac{n_ce^{z_c}}{\sum_jn_je^{z_j}},\quad L=-\log p_{bal}(y|x)
```

Không thể sửa thiếu data bằng một correction đại số: rare classes vẫn có representation uncertainty. Nếu test prior không uniform, mục tiêu cân bằng có thể giảm accuracy thực. Decoupling classifier và representation là một hướng khác cần cô lập.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Long-tailed recognition: prior correction và balanced softmax](../../docs/assets/papers-v2/cvv2-019.webp)

*Hình gốc · Figure 1 · trang PDF 6. [Mở PDF nguồn](https://arxiv.org/pdf/2007.10740#page=6). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Chú ý nơi counts đi vào normalization thay vì nằm ngoài log loss. Đọc evaluation protocol balanced accuracy hay natural frequency trước khi chọn correction.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

So weighted CE với count-shift CE trên cùng logits và kiểm tra gradients khác nhau.

Chạy: `python examples/cvv2/019-balanced-softmax.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
z=torch.randn(5,3,requires_grad=True); y=torch.tensor([0,0,1,2,2])
counts=torch.tensor([100.,20.,3.])
bal=F.cross_entropy(z+counts.log(),y)
weighted=F.cross_entropy(z,y,weight=1/counts)
g1=torch.autograd.grad(bal,z,retain_graph=True)[0]
g2=torch.autograd.grad(weighted,z)[0]
assert not torch.allclose(g1,g2)
print('gradient difference',(g1-g2).norm().item())
```

## Câu hỏi và ablation cần tự trả lời

Tách gain trên head/medium/tail classes. Giữ cùng sampler khi so loss để tránh bù class imbalance hai lần.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2007.10740)
- [PDF gốc](https://arxiv.org/pdf/2007.10740)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-classification](../../projects/cv-classification/README.md) và chạy [notebook từng bước](../../projects/cv-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
