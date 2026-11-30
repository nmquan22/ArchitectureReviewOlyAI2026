# Coreference resolution: span pruning và antecedent marginalization

> NLPV2 · 004/100 · Syntax, semantics and discourse

## Vấn đề nghiên cứu

Coreference nối các mentions cùng thực thể, gồm pronouns và nominal phrases. Model phải quyết định một span có phải mention và antecedent nào trong số spans trước, hoặc dummy antecedent.

## Vì sao phương pháp tiếp theo xuất hiện?

Pipeline mention detector bỏ candidate sớm → enumerate spans dùng shared encoder → joint mention/antecedent scoring → marginalize nhiều gold antecedents thay buộc chọn một annotation link duy nhất.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Span representation nối start, end, width và attention-weighted interior. Mention score giúp pruning; pair score gồm mention terms và antecedent compatibility. Dummy antecedent chứa trường hợp không mention hoặc chưa có antecedent. Gold cluster sinh nhiều valid antecedents, nên loss là log tổng probability trên tập gold, không CE một antecedent tùy ý.

```math
L_i=-\log\sum_{j\in GOLD(i)}p(a_i=j),\quad s(i,j)=s_m(i)+s_m(j)+s_{pair}(i,j)
```

Pruning tạo ceiling mention recall. Coreference clusters được tạo qua transitive closure của links; pair accuracy không trực tiếp bằng cluster metrics như MUC/B³/CEAF. Gold mentions là diagnostic khác end-to-end setting.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Coreference resolution: span pruning và antecedent marginalization](../../docs/assets/papers-v2/nlpv2-004.webp)

*Hình gốc · Figure 1 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1707.07045#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo span proposal tới antecedent scoring, đặc biệt nhánh dummy. Nếu figure là candidate clusters, đừng hiểu mỗi link phải trùng một cây gold duy nhất.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Marginal antecedent likelihood cho một mention với nhiều links đúng; kiểm tra loss tốt hơn việc ép vào một gold antecedent đơn lẻ.

Chạy: `python examples/nlpv2/004-span-coref.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
logits=torch.tensor([.2,1.1,.9,-.5],requires_grad=True)
gold=torch.tensor([False,True,True,False])
logp=logits.log_softmax(0)
loss=-torch.logsumexp(logp[gold],0)
loss.backward();assert loss<=-logp[1]
print('marginal antecedent loss',loss.item())
```

## Câu hỏi và ablation cần tự trả lời

Đo mention recall trước coref score. Khi một cluster chỉ có singleton, dummy antecedent có được tính đúng theo dataset không?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1707.07045)
- [PDF gốc](https://arxiv.org/pdf/1707.07045)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-coreference](../../projects/nlp-coreference/README.md) và chạy [notebook từng bước](../../projects/nlp-coreference/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
