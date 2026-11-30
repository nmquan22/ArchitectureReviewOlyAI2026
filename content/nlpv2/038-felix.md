# Flexible text editing: tagging, reordering và span insertion

> NLPV2 · 038/100 · Generation and transduction

## Vấn đề nghiên cứu

Token tagging thông thường giữ source order nên không biểu diễn reordering lớn; seq2seq linh hoạt nhưng lãng phí khi phần lớn text giữ nguyên.

## Vì sao phương pháp tiếp theo xuất hiện?

Tag editors → FELIX tách tagging/reordering bằng pointer mechanism và insertion bằng masked LM. Tagger quyết định tokens giữ/xóa và thứ tự đi qua source; insertion stage điền spans vào placeholders.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Pointer head tạo permutation/path của kept source tokens, tags xác định insertion positions/lengths theo scheme. Reordered draft chứa masks được MLM fill. Train từng component bằng derived alignments; source/target alignment không unique và insertion length cap tạo representational limits. Pointer prediction không tương đương copy attention distribution mỗi target step.

```math
\tilde x=\operatorname{ReorderTag}(x),\quad p(y|x)=p(\tilde x|x)\,p(y|\tilde x)
```

Editor có thể preserve facts tốt hơn nhưng reordering sai vẫn đổi nghĩa. Nếu target mostly novel, insertion model phải làm phần lớn generation và edit advantage giảm. Evaluate edit locality, exact preservation và latency. Lab source pointer permutation + placeholder only.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Flexible text editing: tagging, reordering và span insertion](../../docs/assets/papers-v2/nlpv2-038.webp)

*Hình gốc · Figure 1 · trang PDF 1. [Mở PDF nguồn](https://arxiv.org/pdf/2003.10687#page=1). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình pointer/tagger tạo reordered draft, MLM xử lý insertion bên trên. Hai stages không phải hai independent encoders đều sinh full target.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab reorder kept tokens và insert masks trước khi generation, không dùng gold target tại inference.

Chạy: `python examples/nlpv2/038-felix.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=['The','very','big','cat'];pointer=[0,2,3];draft=[x[i] for i in pointer];draft.insert(2,'<mask>')
assert draft==['The','big','<mask>','cat']
assert len(set(pointer))==len(pointer)
print('reordered insertion draft:',draft)
```

## Câu hỏi và ablation cần tự trả lời

No reorder vs pointer reorder trên synthetic swaps; vary novel-token ratio để tìm khi editing hết lợi thế. Tách alignment oracle errors và learned pointer errors.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2003.10687)
- [PDF gốc](https://arxiv.org/pdf/2003.10687)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
