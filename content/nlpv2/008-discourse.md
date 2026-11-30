# Discourse parsing: elementary units, relations và document trees

> NLPV2 · 008/100 · Syntax, semantics and discourse

## Vấn đề nghiên cứu

Discourse parsing xây quan hệ giữa elementary discourse units ở mức văn bản: elaboration, contrast, cause và nuclearity. Đây là cấu trúc tổ chức thông tin, không phải sentence-pair similarity đơn thuần.

## Vì sao phương pháp tiếp theo xuất hiện?

Lexical cues và shift–reduce features → học projection để units gần nhau theo quyết định discourse → parser actions kết hợp spans → evaluate tree và relation/nuclearity thay accuracy local action.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

DPLP học latent representation từ sparse surface features và dùng classifier cho shift/reduce decisions. Stack và buffer quyết định actions hợp lệ; reduce tạo larger discourse span và relation. EDU segmentation upstream có thể chi phối toàn pipeline. Bản thân parser encoder không giải quyết việc boundaries input bị sai.

```math
s(a,state)=w_a^T\Phi(state),\quad \hat a=\arg\max_{a\in\mathcal A_{legal}(stack,buffer)}s(a,state)
```

RST tree parsing khác shallow PDTB relation identification: labels, units và inference không hoán đổi. Domain shift lexical markers có thể làm parser nhầm topical change với rhetorical relation.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Discourse parsing: elementary units, relations và document trees](../../docs/assets/papers-v2/nlpv2-008.webp)

*Hình gốc · Figure 2 · trang PDF 4. [Mở PDF nguồn](https://aclanthology.org/P14-1002.pdf#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Tìm stack, buffer và discourse spans khi đọc hình hoặc phương pháp. Relation label và nuclearity gắn với reduce action, không phải nhãn một token riêng.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab kiểm tra stack/buffer transition legality, chưa học DPLP representation. Đây là phần inference constraint giúp hiểu vì sao classifier không được chọn mọi action ở mọi step.

Chạy: `python examples/nlpv2/008-discourse.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
stack=[];buffer=list(range(4));actions=[]
while buffer:stack.append(buffer.pop(0));actions.append('SHIFT')
while len(stack)>1:
    right=stack.pop();left=stack.pop();stack.append((left,right));actions.append('REDUCE')
assert len(stack)==1 and len(actions)==7
print('binary discourse skeleton',stack[0])
```

## Câu hỏi và ablation cần tự trả lời

Sai EDU segmentation làm span F1 giảm thế nào? So parser được goldEDUs với predictedEDUs, không cộng hai settings vào cùng bảng không chú thích.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://aclanthology.org/P14-1002.pdf)
- [PDF gốc](https://aclanthology.org/P14-1002.pdf)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
