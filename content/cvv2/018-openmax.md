# Open-set recognition và extreme-value tail modeling

> CVV2 · 018/100 · Learning under distribution shift

## Vấn đề nghiên cứu

Open-set recognition phải giữ khả năng phân loại known classes và dành probability mass cho unknown. OpenMax dùng tail distances tới class activation centers, không chỉ thêm một unknown softmax neuron với nhãn tùy ý.

## Vì sao phương pháp tiếp theo xuất hiện?

Threshold maximum confidence → confidence quá cao với unknown → mô hình hóa khoảng cách tới mean activation vectors → dùng extreme-value tail fit để điều chỉnh known scores và chuyển mass sang unknown.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Tính mean activation vector theo class từ samples được phân loại đúng; fit Weibull tail cho các distances lớn. Test sample có activation xa class center sẽ bị giảm phần score của top classes. Cần đọc đúng metric distance và tail fitting; nearest center distance riêng chưa là OpenMax đầy đủ.

```math
\omega_k(x)=\alpha_kF_k^{Weibull}(d(v(x),\mu_k)),\quad \hat v_k=(1-\omega_k)v_k
```

Feature space và tail sample count ảnh hưởng ước lượng. Unknown không là một class thống nhất; threshold/class calibration cần kiểm tra under shift. Tỷ lệ unknown trong evaluation cũng làm accuracy tổng thay đổi dù detector không đổi.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Open-set recognition và extreme-value tail modeling](../../docs/assets/papers-v2/cvv2-018.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/1511.06233#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo vector activations trước softmax rồi bước recalibration sang unknown. Phần fitted tails phải được học từ data train/calibration, không từ unknown test labels.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab minh họa tail-survival computation với distribution đã cho, không fit OpenMax đầy đủ hoặc tái hiện score paper.

Chạy: `python examples/cvv2/018-openmax.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
d=torch.tensor([.1,.5,1.,2.,4.])
shape,scale=2.,1.5
cdf=1-torch.exp(-(d/scale).pow(shape))
retained=1-cdf
assert (retained[1:]<=retained[:-1]).all()
print('tail-based retained mass',retained.tolist())
```

## Câu hỏi và ablation cần tự trả lời

Phân biệt open-set classification accuracy với binary OOD AUROC. Nếu two known classes có độ phân tán khác nhau, một global distance threshold có vấn đề gì?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1511.06233)
- [PDF gốc](https://arxiv.org/pdf/1511.06233)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ood](../../projects/cv-ood/README.md) và chạy [notebook từng bước](../../projects/cv-ood/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
