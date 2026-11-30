# Class-incremental recognition với exemplars và distillation

> CVV2 · 013/100 · Learning under distribution shift

## Vấn đề nghiên cứu

Class-incremental learning thêm classes mới mà không giữ toàn dữ liệu cũ. Khác domain adaptation: label space mở rộng, model phải nhận diện đồng thời classes cũ và mới.

## Vì sao phương pháp tiếp theo xuất hiện?

Fine-tune chỉ data mới → catastrophic forgetting → rehearsal exemplars giữ một phần data cũ → distillation giữ outputs cũ và nearest-mean exemplar classifier giảm lệch classifier mới.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

iCaRL chọn exemplars bằng herding để mean subset xấp xỉ class mean. Khi bộ nhớ tổng cố định, số exemplars/class giảm theo số classes. Distillation targets từ model cũ phải đóng băng trước update. Representation đổi khiến exemplars cũ cũng cần re-encode để tính class means mới.

```math
L=L_{new}+\lambda\,BCE(\sigma(z_{student,old}),\sigma(z_{teacher,old})),\quad \hat y=\arg\min_k\|f(x)-|E_k|^{-1}\sum_{e\in E_k}f(e)\|
```

Rehearsal memory budget phải bao gồm images/features và metadata. Accuracy cuối không cho biết quên ở bước nào; báo average incremental accuracy và forgetting. Test-task identity có được cho không làm thay đổi độ khó rất lớn.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Class-incremental recognition với exemplars và distillation](../../docs/assets/papers-v2/cvv2-013.webp)

*Hình gốc · Figure 1 · trang PDF 1. [Mở PDF nguồn](https://arxiv.org/pdf/1611.07725#page=1). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Nhìn hai thành phần độc lập: exemplar management và representation learning. Chọn exemplars không phải random sampling bắt buộc; classifier có thể dùng means thay learned logits.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Implement một bước greedy herding theo sai số class mean; kiểm tra selected indices khác nhau.

Chạy: `python examples/cvv2/013-icarl.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=F.normalize(torch.randn(20,8),dim=-1); mu=x.mean(0)
chosen=[]; total=torch.zeros(8)
for k in range(4):
    errors=((total[None]+x)/(k+1)-mu).square().sum(-1)
    if chosen: errors[chosen]=float('inf')
    idx=int(errors.argmin()); chosen.append(idx); total+=x[idx]
assert len(set(chosen))==4
print('mean approximation error',(x[chosen].mean(0)-mu).norm().item())
```

## Câu hỏi và ablation cần tự trả lời

Giữ tổng memory bằng nhau khi so reservoir/random/herding. Nếu representation đổi mạnh, old prototypes có stale hay không?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1611.07725)
- [PDF gốc](https://arxiv.org/pdf/1611.07725)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-classification](../../projects/cv-classification/README.md) và chạy [notebook từng bước](../../projects/cv-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
