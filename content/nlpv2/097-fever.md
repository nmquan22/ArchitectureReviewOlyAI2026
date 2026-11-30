# Fact verification: evidence retrieval và claim–evidence inference

> NLPV2 · 097/100 · Language science and grounded evaluation

## Vấn đề nghiên cứu

Fact verification cần truy xuất evidence rồi quyết định SUPPORTS, REFUTES hoặc NOT ENOUGH INFO. Claim classifier dựa memory chưa chứng minh evidence hỗ trợ; lexical overlap xuất hiện ở cả support và refute.

## Vì sao phương pháp tiếp theo xuất hiện?

FEVER tổ chức pipeline document retrieval, sentence selection và verifier. Cần nhiều trang cùng nhau trong một số claims, nên retrieval một câu liên quan chưa đủ; hướng nâng cấp là reasoning trên evidence sets.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Truy xuất Wikipedia documents, chọn sentences/evidence sets, rồi verifier đọc claim và evidence. Gold có thể có nhiều alternative sets hợp lệ. FEVER score yêu cầu label đúng và đủ một evidence set cho supported/refuted claims. NEI nghĩa thiếu evidence trong scope, không tự có nghĩa claim false. Oracle gold pages chỉ là phép tách bottleneck, không full pipeline.

```math
P(label|claim)=\sum_EP(E|claim)P(label|claim,E)
```

Corpus/version thay đổi facts và retrieval space, phải giữ benchmark cố định. Báo label accuracy, evidence precision/recall và FEVER score. Evidence misses, verifier errors và incomplete sets cần phân tích riêng; tránh gán mọi lỗi cho NLI head.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Fact verification: evidence retrieval và claim–evidence inference](../../docs/assets/papers-v2/nlpv2-097.webp)

*Hình gốc · Figure 1 · trang PDF 2. [Mở PDF nguồn](https://arxiv.org/pdf/1803.05355#page=2). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình claim cần nhiều pages giải thích complete evidence set. Một sentence đúng chưa đủ nếu quan hệ cần nối facts từ hai entities.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab kiểm tra đủ một trong các alternative evidence sets; partial hit không được tính complete.

Chạy: `python examples/nlpv2/097-fever.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
gold=[{('PageA',2),('PageB',4)},{('PageC',1)}];pred={('PageA',2)}
complete=any(g<=pred for g in gold);assert not complete
pred.add(('PageB',4));assert any(g<=pred for g in gold)
print('complete multi-page evidence recovered')
```

## Câu hỏi và ablation cần tự trả lời

Oracle documents/sentences so với retrieved pipeline. Kiểm tra lexical-overlap support/refute controls, NEI và evidence-set completeness.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1803.05355)
- [PDF gốc](https://arxiv.org/pdf/1803.05355)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-candidates](../../projects/nlp-candidates/README.md) và chạy [notebook từng bước](../../projects/nlp-candidates/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
