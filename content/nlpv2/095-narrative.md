# Narrative completion và commonsense event coherence

> NLPV2 · 095/100 · Language science and grounded evaluation

## Vấn đề nghiên cứu

Narrative completion cần ending hợp causal chain, thời gian và cảm xúc của cả câu chuyện. Semantic similarity với câu cuối chưa đủ, và annotation style có thể tiết lộ đáp án.

## Vì sao phương pháp tiếp theo xuất hiện?

Story Cloze cung cấp four-sentence context và hai endings. Taskpaper chủ yếu đóng góp corpus/evaluation; pairwise encoder là baseline học, sau đó có thể thêm event-chain hoặc contrastive coherence thay vì gán một winning architecture không được xác minh.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Dùng shared encoder đọc context cùng từng ending, score rồi softmax trong question. Hard negatives cần tương tự về style/length để buộc đọc nội dung. Nếu thêm event/character graph phải giữ correspondence và chronology. Candidate order randomization và context-length ablation kiểm tra scoring có dựa câu chuyện thật không.

```math
p(e_k|C)=\operatorname{softmax}_k g(E([C;e_k]))
```

Ending-only baseline mạnh là dấu hiệu dataset artifacts. Giữ story-disjoint split và kiểm tra human plausibility của negatives. Accuracy chọn một trong hai endings không chứng minh model tự sinh được chuyện nhất quán.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Narrative completion và commonsense event coherence](../../docs/assets/papers-v2/nlpv2-095.webp)

*Hình gốc · Figure 1 · trang PDF 4. [Mở PDF nguồn](https://aclanthology.org/N16-1098.pdf#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình narrative chain liên hệ events qua characters; bảng good/bad stories minh họa annotation criteria, không phải neural architecture.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab shared scorer có candidate-order equivariance: đổi chỗ candidates phải đổi chỗ probabilities.

Chạy: `python examples/nlpv2/095-narrative.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(3,2,24);score=nn.Linear(24,1);p=score(x).squeeze(-1).softmax(-1);swapped=score(x.flip(1)).squeeze(-1).softmax(-1)
assert torch.allclose(swapped,p.flip(1))
print('ending-choice probabilities:',p.tolist())
```

## Câu hỏi và ablation cần tự trả lời

Ending-only, context-only và full controls; shuffle earlier sentences, đổi time/character cues. Thử negatives cùng style để giảm annotation shortcuts.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://aclanthology.org/N16-1098.pdf)
- [PDF gốc](https://aclanthology.org/N16-1098.pdf)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-candidates](../../projects/nlp-candidates/README.md) và chạy [notebook từng bước](../../projects/nlp-candidates/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
