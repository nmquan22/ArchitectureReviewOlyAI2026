# Grammatical error correction như token edit classification

> NLPV2 · 037/100 · Generation and transduction

## Vấn đề nghiên cứu

Grammatical error correction thường chỉ đổi ít tokens. Seq2seq viết lại toàn câu tốn decoding và có thể thay đổi phần vốn đúng.

## Vì sao phương pháp tiếp theo xuất hiện?

Sequence rewriting → GECToR sequence tagging: encoder contextualize tokens, classifier dự đoán KEEP/DELETE/REPLACE/APPEND và transformations; nhiều passes xử lý edits có tương tác. Gắn head là phần dễ, thiết kế edit vocabulary/alignment và decoding mới là trung tâm.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Align source-target để sinh tags cho mỗi source token, special start position hỗ trợ insert đầu câu. Tag space gồm lexical edits và morphology transformations. Apply tags deterministic, tokenize lại và chạy pass kế. Confidence thresholds và minimum correction probability điều chỉnh precision/recall; không tune trên test.

```math
p(t_1,..,t_N|x)\approx\prod_i p(t_i|H(x)),\quad x^{k+1}=\operatorname{ApplyTags}(x^k,t^k)
```

Một pass không encode mọi many-to-many edit; label vocabulary coverage tạo upper bound. Subword→word alignment phải rõ, grammar tags thường word-level. F0.5 ưu tiên precision, khác accuracy trên nhiều KEEP tokens; tag accuracy cao có thể không sửa gì. Train stages/synthetic data trong paper là phần performance, không chỉ architecture.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Bảng gốc: Grammatical error correction như token edit classification](../../docs/assets/papers-v2/nlpv2-037.webp)

*Bảng gốc · Table 3 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2005.12592#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Bảng iterative correction trong paper phù hợp để đọc tags→draft→pass kế; paper không có architecture figure, dùng table/đoạn phương pháp và code tự kiểm chứng.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab deterministic edit vocabulary và apply cùng lúc trên source positions, tránh index shifts khi sửa in-place.

Chạy: `python examples/nlpv2/037-gector.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=['She','go','school'];tags=['KEEP','REPLACE:goes','APPEND:today'];out=[]
for w,t in zip(x,tags):
 if t=='KEEP':out.append(w)
 elif t.startswith('REPLACE:'):out.append(t.split(':',1)[1])
 elif t.startswith('APPEND:'):out.extend([w,t.split(':',1)[1]])
 elif t!='DELETE':raise ValueError(t)
assert out==['She','goes','school','today']
print('tag edits:',out)
```

## Câu hỏi và ablation cần tự trả lời

Compute oracle tag coverage trên target corpus trước train. So1/2/3passes, report F0.5 và meaning changes; kiểm tra lỗi hiếm không bị KEEP majority che mất.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2005.12592)
- [PDF gốc](https://arxiv.org/pdf/2005.12592)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-editing](../../projects/nlp-editing/README.md) và chạy [notebook từng bước](../../projects/nlp-editing/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
