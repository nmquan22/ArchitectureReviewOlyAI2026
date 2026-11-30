# Learning with noisy labels bằng loss mixture và co-training

> CVV2 · 020/100 · Learning under distribution shift

## Vấn đề nghiên cứu

DivideMix xem samples có thể mislabeled như một semi-supervised problem. Cơ chế chính là chia clean/noisy bằng loss mixture và dùng hai networks để giảm confirmation bias.

## Vì sao phương pháp tiếp theo xuất hiện?

Train mọi noisy label bằng CE → model nhớ noise → dùng small-loss để ước lượng clean probability → một network tạo partition cho network kia, rồi label refinement/co-guessing và MixMatch-style training.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Loss normalized theo sample được fit two-component mixture; posterior clean probability dùng để blend observed label với prediction. Hai model không nên dùng chính partition của mình như bằng chứng độc lập. Small loss chỉ là heuristic: minority/hard clean examples có thể bị gán noisy.

```math
\tilde y=w_{clean}y_{observed}+(1-w_{clean})p_{model},\quad y_{sharp}=\operatorname{Normalize}(\tilde y^{1/T})
```

Noise process dependent on instance/class có thể phá small-loss separation. Warmup quá lâu cho phép nhớ noise, quá ngắn chưa có separation. Accuracy trên noisy train không đo khả năng khử nhãn sai.

<!-- OWN_FLOW_START -->
## Sơ đồ cơ chế để đối chiếu

![Sơ đồ giải thích tự vẽ: Learning with noisy labels bằng loss mixture và co-training](../../docs/assets/flows-v2/cvv2-020.svg)

*Sơ đồ giải thích tự vẽ từ cơ chế trong bài. Các nhánh train/inference cần đọc cùng phần mô tả và hình paper phía dưới.*
<!-- OWN_FLOW_END -->

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Learning with noisy labels bằng loss mixture và co-training](../../docs/assets/papers-v2/cvv2-020.webp)

*Hình gốc · Figure 1 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2002.07394#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc luồng cross-network partition trước: đó là nguồn “divide” khác với model tự chọn data dễ. Sau đó mới đọc augmentation và mixup.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Cô lập posterior-weighted label refinement và sharpening; đảm bảo pseudo target detach, không backprop qua cả target để tối ưu nghiệm trivial.

Chạy: `python examples/cvv2/020-dividemix.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
observed=F.one_hot(torch.tensor([0,1,2,0]),3).float()
p=torch.randn(4,3).softmax(-1).detach(); clean=torch.tensor([.9,.6,.2,.1])[:,None]
ref=clean*observed+(1-clean)*p
sharp=ref.pow(2); sharp=sharp/sharp.sum(-1,keepdim=True)
assert torch.allclose(sharp.sum(-1),torch.ones(4))
print('refined targets',sharp.tolist())
```

## Câu hỏi và ablation cần tự trả lời

Phân tích clean/noisy selection theo class và độ khó. Nếu noisy labels có systematic class flips, hai networks có thể đồng thuận sai thế nào?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2002.07394)
- [PDF gốc](https://arxiv.org/pdf/2002.07394)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-noisy-labels](../../projects/cv-noisy-labels/README.md) và chạy [notebook từng bước](../../projects/cv-noisy-labels/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
