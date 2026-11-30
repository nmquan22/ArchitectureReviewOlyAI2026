# Low-rank adaptation và effective update subspaces

> NLPV2 · 078/100 · Learning, adaptation and optimization

## Vấn đề nghiên cứu

Fine-tune mọi weight của pretrained model tốn optimizer states và tạo nhiều checkpoints lớn cho từng task. Updates có thể nằm trong low-dimensional subspace.

## Vì sao phương pháp tiếp theo xuất hiện?

Full fine-tuning/adapters→LoRA factorize weight update ΔW=BA rankr, freeze baseW. Two low-rank matrices học residual linear update, có thể merge vào W khi inference; đây không bảo đảm every task intrinsic rank nhỏ.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

For W∈R^(dout×din), A∈R^(r×din),B∈R^(dout×r), scale α/r. Initialize A random,B0 để initial function giữ base. Dropout/target modules/rank allocation theo task. Biases/layer norms có train hay không cần ghi, not automatic. Merge phải cùng dtype/quantization conventions.

```math
y=Wx+\frac\alpha r BAx,\quad \operatorname{rank}(BA)\le r
```

Base weights vẫn phải fit memory, PEFT không tự giảm forward activation cost. Rank high có thể overfit, rank low không đủ complex domain shift. Train-from-scratch base random+LoRA freeze thường không thay full scratch training. Lab zero-init and gradient paths.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Low-rank adaptation và effective update subspaces](../../docs/assets/papers-v2/nlpv2-078.webp)

*Hình gốc · Figure 1 · trang PDF 1. [Mở PDF nguồn](https://arxiv.org/pdf/2106.09685#page=1). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Figure base frozen và A/B update, with B starts zero. Không có extra sequential token-generation mechanism; LoRA sửa linear map.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab B0 gives unchanged output, first step B gradient nonzero while A gradient zero.

Chạy: `python examples/nlpv2/078-lora.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(5,12);base=nn.Linear(12,8,bias=False);base.weight.requires_grad_(False);A=nn.Parameter(torch.randn(3,12)*.01);B=nn.Parameter(torch.zeros(8,3))
y=base(x)+(x@A.T)@B.T;assert torch.equal(y,base(x))
y.square().mean().backward();assert B.grad.abs().sum()>0 and A.grad.abs().sum()==0
print('LoRA parameters / full:',A.numel()+B.numel(),base.weight.numel())
```

## Câu hỏi và ablation cần tự trả lời

Rank/target module sweep fixed train budget; compare full fine-tune and head-only. Verify merged/unmerged logits numerical equality and forgetting across tasks.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2106.09685)
- [PDF gốc](https://arxiv.org/pdf/2106.09685)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
