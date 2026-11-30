# Text simplification với controllable generation và mined pairs

> NLPV2 · 039/100 · Generation and transduction

## Vấn đề nghiên cứu

Sentence simplification phải giảm lexical/syntactic complexity nhưng giữ nghĩa; chỉ rút ngắn có thể bỏ facts, paraphrase bình thường chưa chắc dễ đọc.

## Vì sao phương pháp tiếp theo xuất hiện?

Supervised simplification có ít aligned data → MUSS mine paraphrases từ corpora và học controllable generation với control attributes như length, lexical/syntactic complexity. Unsupervised chỉ nói về không dùng simplification pairs human, vẫn dựa pretrained models/mining resources.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Mine semantic-near sentence pairs, filter quality và train seq2seq với control tokens/ratios. Các controls ảnh hưởng target length, lexical rank, parse depth/edits theo feature design. Inference chọn target ratios cho mức đơn giản; controls là coarse statistical handles, không hard guarantees. Meaning preservation cần evaluate độc lập với simplicity.

```math
p(y|x,c_{len},c_{lex},c_{syn},c_{edit}),\quad c_{len}=|y|/|x|
```

SARI chấm add/keep/delete với references, có thể reward deletion quá mạnh nếu dùng đơn lẻ. FKGL/readability không đo factuality; multiple valid simplifications cần references phong phú. Mining near-duplicate leakage và domain/language shifts phải kiểm soát. Lab chỉ condition controls vào encoder features.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Text simplification với controllable generation và mined pairs](../../docs/assets/papers-v2/nlpv2-039.webp)

*Hình gốc · Figure 1 · trang PDF 7. [Mở PDF nguồn](https://arxiv.org/pdf/2005.00352#page=7). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Paper figure là ablation kết quả mining/scale, đọc để tách gain do data và do controls. Theo phương pháp mining/filtering thay vì suy rằng chỉ đổi decoder là đủ.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab discretize length/complexity controls thành embedding prefix cho encoder, không tái tạo mining pipeline.

Chạy: `python examples/nlpv2/039-muss.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
emb=nn.Embedding(50,16);control=nn.Embedding(8,16);tokens=torch.tensor([[2,9,8,4]])
ids=torch.tensor([[1,5]]);x=torch.cat([control(ids),emb(tokens)],1)
assert x.shape==(1,6,16)
print('control-prefix tokens:',tuple(x.shape))
```

## Câu hỏi và ablation cần tự trả lời

Sweep control strength, report SARI, meaning entailment và human simplicity. Cố định length để xem lexical/syntactic simplification thực sự có cải thiện không.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2005.00352)
- [PDF gốc](https://arxiv.org/pdf/2005.00352)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
