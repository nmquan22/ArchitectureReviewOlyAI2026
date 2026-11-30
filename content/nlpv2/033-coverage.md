# Coverage modeling để giảm under-translation và repetition

> NLPV2 · 033/100 · Generation and transduction

## Vấn đề nghiên cứu

NMT attention có thể bỏ sót phrase hoặc dịch một phrase nhiều lần vì mỗi decoder step không biết mức đã được dịch của source positions.

## Vì sao phương pháp tiếp theo xuất hiện?

Soft attention độc lập theo step → coverage models tích lũy lịch sử attention hoặc neural coverage state. Attention kế tiếp được condition theo mức coverage, mang ý tưởng fertility từ statistical MT vào neural decoding.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Linguistic coverage thường sum attention và normalize theo fertility dự đoán; neural coverage dùng recurrent state cho từng source word. Coverage đi vào attention energy, không chỉ penalty sau output. Attention mass không tương đương word alignment perfect; một source token có thể cần nhiều target tokens.

```math
e_{ti}=v^T\tanh(W_hh_i+W_ss_{t-1}+W_c c_{t-1,i}),\quad c_{ti}=c_{t-1,i}+a_{ti}/\phi_i
```

Cố ép attention sum=1 cho mỗi source token có thể sai khi translation fertility khác nhau. Transformer multihead attention có interpretation phức tạp hơn additive single-head NMT. Đánh giá under/over-translation, length và BLEU/COMET theo proper setup; target length tăng không tự là improved adequacy.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Coverage modeling để giảm under-translation và repetition](../../docs/assets/papers-v2/nlpv2-033.webp)

*Hình gốc · Figure 2 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/1601.04811#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo coverage state nối qua decoder steps và đi vào attention. Nó lưu thông tin theo source position, khác decoder hidden state tổng hợp toàn câu.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab attention energy thêm penalty từ accumulated coverage để nhìn redistribution, là toy linguistic bias không full recurrent coverage paper.

Chạy: `python examples/nlpv2/033-coverage.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
energy=torch.tensor([2.,2.,1.]);coverage=torch.tensor([1.5,0.,0.])
before=energy.softmax(0);after=(energy-2*coverage).softmax(0)
assert after[0]<before[0] and after[1]>before[1]
print('attention before/after coverage:',before.tolist(),after.tolist())
```

## Câu hỏi và ablation cần tự trả lời

So coverage penalty-only với coverage-conditioned attention; kiểm tra entities/phrases fertility cao. Phân tích repeat counts và omissions bằng alignments/human checks.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1601.04811)
- [PDF gốc](https://arxiv.org/pdf/1601.04811)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
