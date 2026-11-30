# Iterative masked generation và confidence-based refinement

> NLPV2 · 035/100 · Generation and transduction

## Vấn đề nghiên cứu

One-shot parallel generation nhanh nhưng không sửa được low-confidence token bằng context target tốt hơn. Full AR thì lại tuần tự từng token.

## Vì sao phương pháp tiếp theo xuất hiện?

NAT một lượt → conditional masked language model với Mask-Predict. Dự đoán length, fill all masks parallel, rồi lặp: giữ tokens tự tin, mask lại phần confidence thấp giảm dần qua iterations.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Train chọn subset target positions để mask, model dự đoán masked tokens conditioned on source và unmasked target. Inference bắt đầu all-mask ở predicted length; mỗi iteration score tokens và remask n_t thấp nhất. Length beams có thể chạy song song; output length fixed trong refinement, khác Levenshtein insert/delete.

```math
n_t=\lfloor N(1-t/T)\rfloor,\quad M_t=\operatorname{BottomK}_{i}(p(y_i),n_t)
```

Token confidence cần update theo current context, không giữ stale scores tùy tiện. Repeated tokens có thể tự củng cố nếu confident sai; length sai không sửa trong fixed-length pass. Distillation và length beam là confounds speed/quality. Lab chỉ remasking schedule/selection.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Iterative masked generation và confidence-based refinement](../../docs/assets/papers-v2/nlpv2-035.webp)

*Hình gốc · Figure 1 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1904.09324#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình iterative tokens màu vàng cho các vị trí bị dự đoán lại. Phân biệt iteration count cố định với AR target length steps.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab chọn low-confidence positions, giữ high-confidence và kiểm tra số masks giảm đúng schedule.

Chạy: `python examples/nlpv2/035-mask-predict.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
y=torch.tensor([4,8,2,9,1,5]);confidence=torch.tensor([.9,.2,.7,.1,.8,.3]);T=4
counts=[]
for t in range(1,T+1):
 k=int(len(y)*(1-t/T));mask=torch.zeros_like(y,dtype=torch.bool);mask[confidence.argsort()[:k]]=True;counts.append(int(mask.sum()))
assert counts==[4,3,1,0]
print('mask counts per iteration:',counts)
```

## Câu hỏi và ablation cần tự trả lời

Evaluate quality vs2/4/10iterations; oracle length vs predicted. Cố ý đưa confident wrong token xem schedule có sửa được không, và so entropy vs max-prob masking.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1904.09324)
- [PDF gốc](https://arxiv.org/pdf/1904.09324)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
