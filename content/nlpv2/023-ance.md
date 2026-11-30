# Hard-negative dense retrieval và asynchronous indexing

> NLPV2 · 023/100 · Retrieval and knowledge access

## Vấn đề nghiên cứu

In-batch negatives phần lớn quá dễ; model học tách random documents nhưng vẫn nhầm passages rất gần query trong corpus. Hard negatives phải cập nhật theo encoder đang học.

## Vì sao phương pháp tiếp theo xuất hiện?

BM25 negatives cố định → dense hard negatives. ANCE định kỳ xây ANN index bằng encoder snapshot, mine nearest non-positive documents toàn corpus và dùng chúng train model. Asynchronous index refresh giải bottleneck không thể re-encode corpus mỗi optimizer step.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Query/document dual encoders, contrastive softmax trên positive và mined negatives. Background process cập nhật document embeddings/index; training đọc negatives từ index hơi cũ. Staleness tạo trade-off giữa mining cost và negative difficulty. Gold-label incomplete khiến nearest “negative” đôi khi là relevant false negative.

```math
L=-\log\frac{e^{q^Td^+}}{e^{q^Td^+}+\sum_{d^-\in ANN(q)}e^{q^Td^-}}
```

Mining train queries trong test corpus có thể là transductive protocol riêng, phải công khai. Chỉ nhìn train loss giảm không biết negatives có useful hay false. Report retrieval metrics trên held-out queries và index age. In-batch/all-gather làm negative count khác nhau nên fairness cần fix training budget.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Hard-negative dense retrieval và asynchronous indexing](../../docs/assets/papers-v2/nlpv2-023.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/2007.00808#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình query neighborhood giải thích random/BM25/dense negatives khác vị trí nào. Đọc thêm asynchronous index/training loop; hình embedding cloud không phải bảo đảm mining không có false negatives.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab hard-negative selection loại positive ID và so similarity với random negative; exact search toy thay cho ANN.

Chạy: `python examples/nlpv2/023-ance.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
d=F.normalize(torch.randn(200,32),dim=-1);gold=17;q=d[gold]+.1*torch.randn(32)
s=q@d.T;s[gold]=-torch.inf;hard=s.topk(5).indices
assert gold not in hard.tolist()
print('hard negative similarities:',s[hard].tolist(),'random',s[90].item())
```

## Câu hỏi và ablation cần tự trả lời

Sweep refresh interval với fixed encoder steps; đo false-negative rate trên judged subset. So static negatives, refreshed negatives và mixed easy/hard để kiểm tra collapse/overfitting.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2007.00808)
- [PDF gốc](https://arxiv.org/pdf/2007.00808)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-retrieval](../../projects/nlp-retrieval/README.md) và chạy [notebook từng bước](../../projects/nlp-retrieval/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
