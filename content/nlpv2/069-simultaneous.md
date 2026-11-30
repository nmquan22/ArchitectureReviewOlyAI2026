# Simultaneous translation: wait-k và latency–quality frontier

> NLPV2 · 069/100 · Multilingual and discrete representation

## Vấn đề nghiên cứu

Simultaneous translation phải bắt đầu nói khi source chưa kết thúc; full-source encoder-decoder latency cao còn đọc quá ít dễ chọn target order sai.

## Vì sao phương pháp tiếp theo xuất hiện?

Offline MT→STACL prefix-to-prefix wait-k: sau đọc k source tokens, mỗi target step đọc thêm một source token. Implicit anticipation học đoán cấu trúc chưa nghe; policy tạo controllable quality-latency trade-off.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

At target step t, allowed source prefix g(t)=min(k+t−1,|x|). Encoder/self-attention phải causal/incremental để prefix features không leak future; decoder cross-attention mask theo g(t). Train và inference policy cần aligned, source/target length differences ảnh hưởng end-of-source behavior.

```math
p(y|x)=\prod_tp(y_t|y_{<t},x_{\le g(t)}),\quad g(t)=\min(k+t-1,|x|)
```

BLEU alone không đo streaming utility; Average Lagging và actual computation/audio latency là các khái niệm khác. Fixed wait-k không adapt difficulty, distant word orders gây anticipation errors. Lab visibility mask, không simultaneous ASR pipeline.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Simultaneous translation: wait-k và latency–quality frontier](../../docs/assets/papers-v2/nlpv2-069.webp)

*Hình gốc · Figure 1 · trang PDF 1. [Mở PDF nguồn](https://arxiv.org/pdf/1810.08398#page=1). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình READ/WRITE staircase cho thấy target emission trước source end. Distinguish observed prefix và anticipated semantics; hidden future không được lọt qua encoder.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab source-prefix cross-attention mask theo wait-k, verify no future source.

Chạy: `python examples/nlpv2/069-simultaneous.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
s,t,k=9,6,3;g=torch.minimum(torch.arange(1,t+1)+k-1,torch.tensor(s));mask=torch.arange(s)[None,:]>=g[:,None]
assert (~mask[0]).sum()==3 and (~mask[3]).sum()==6
print('source tokens read per target step:',g.tolist())
```

## Câu hỏi và ablation cần tự trả lời

Sweep k quality-latency curve; compare fixed and adaptive read policies. Test source reorderings và variable speech rates, include encoder recomputation time.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1810.08398)
- [PDF gốc](https://arxiv.org/pdf/1810.08398)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
