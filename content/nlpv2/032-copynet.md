# Copy mechanism và extended output vocabulary

> NLPV2 · 032/100 · Generation and transduction

## Vấn đề nghiên cứu

Copying và generation không phải hai vocabularies rời nhau: một từ có thể nằm cả source lẫn vocabulary. Decoder còn cần nhớ vị trí đã copy để tiếp tục một chuỗi tên hoặc đoạn text.

## Vì sao phương pháp tiếp theo xuất hiện?

Pointer mechanism → CopyNet hợp nhất generate/copy scores bằng cùng normalization và bổ sung selective read trong recurrence. Khác pointer-generator gate, hai branches cạnh tranh trong một partition function theo formulation paper.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Generate score trên vocabulary, copy score theo encoder source positions. Probability word cộng copy positions có cùng identity. Selective read dùng previous emitted word để lấy context của positions tương ứng, giúp location-aware continuation. Source unknown words có thể copy dù không có fixed-vocab embedding; phải maintain source-specific identifiers.

```math
P(y)=\frac{e^{\psi_g(y)}+\sum_{j:x_j=y}e^{\psi_c(j)}}{Z},\quad Z=\sum_v e^{\psi_g(v)}+\sum_j e^{\psi_c(j)}
```

Đừng lấy mean probs của hai branches rồi gọi CopyNet: shared normalization và selective state là khác biệt. Copy positions nhiều có thể tạo frequency bias. Exact-match structured outputs và entity fidelity quan trọng hơn chỉ BLEU. Lab shared partition function và repeated identity aggregation.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Copy mechanism và extended output vocabulary](../../docs/assets/papers-v2/nlpv2-032.webp)

*Hình gốc · Figure 2 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/1603.06393#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình haitập vocabulary/source và giao nhau: cùng token có hai cơ chế tạo output. Đọc recurrence/selective read để hiểu copy liên tiếp.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab merge generate/copy logits bằng logsumexp rồi scatter theo token identity.

Chạy: `python examples/nlpv2/032-copynet.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
g=torch.tensor([1.,.5,-.2]);c=torch.tensor([.3,1.2,.8]);ids=torch.tensor([1,3,1]);allscore=torch.cat([g,c]);prob=allscore.softmax(0)
out=torch.zeros(4);out[:3]=prob[:3];out.scatter_add_(0,ids,prob[3:])
assert torch.allclose(out.sum(),torch.tensor(1.))
print('shared-normalizer word probabilities:',out.tolist())
```

## Câu hỏi và ablation cần tự trả lời

So gate mixture với shared normalizer cùng encoder; source có tên lặp nhiều thì distribution đổi thế nào? Tách exact copying và reordering trong evaluation.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1603.06393)
- [PDF gốc](https://arxiv.org/pdf/1603.06393)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
