# Edit-based generation: deletion và insertion thay next-token loop

> NLPV2 · 036/100 · Generation and transduction

## Vấn đề nghiên cứu

Fixed-length refinement không sửa omission bằng chèn hay redundancy bằng xóa. Sequence editing cần thay đổi cấu trúc target trong quá trình decoding.

## Vì sao phương pháp tiếp theo xuất hiện?

NAT Mask-Predict → Levenshtein Transformer với deletion và insertion operations. Mô hình học xóa tokens sai, chèn placeholders giữa tokens rồi fill parallel, có thể sinh từ rỗng hoặc refine một draft có sẵn.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Ba heads: token deletion binary, placeholder count cho gaps, token prediction tại placeholders. Oracle edit policy từ edit distance cung cấp supervision, imitation learning/roll-in states giúp model gặp own errors. EOS/BOS boundaries và operation ordering bảo đảm sequence hợp lệ. Iteration dừng khi không còn edits hoặc tới cap.

```math
y^{k+1}=\operatorname{Fill}(\operatorname{Insert}(\operatorname{Delete}(y^k)))
```

Head accuracy riêng không bảo đảm stable editing loop; insert/delete có thể oscillate. Max inserts, length cap và stop rule ảnh hưởng latency/quality. Edit distance oracle có nhiều optimal alignments, tạo training choices. Lab apply edit operations deterministic, không full imitation policy.

<!-- OWN_FLOW_START -->
## Sơ đồ cơ chế để đối chiếu

![Sơ đồ giải thích tự vẽ: Edit-based generation: deletion và insertion thay next-token loop](../../docs/assets/flows-v2/nlpv2-036.svg)

*Sơ đồ giải thích tự vẽ từ cơ chế trong bài. Các nhánh train/inference cần đọc cùng phần mô tả và hình paper phía dưới.*
<!-- OWN_FLOW_END -->

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Edit-based generation: deletion và insertion thay next-token loop](../../docs/assets/papers-v2/nlpv2-036.webp)

*Hình gốc · Figure 1 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/1905.11006#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Theo deletion, placeholder insertion rồi token prediction heads. Cấu trúc decoding có operations khác nhau, không phải một LM head lặp trên same length.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab xóa token rồi chèn placeholder giữa các tokens, giữ BOS/EOS không bị xóa.

Chạy: `python examples/nlpv2/036-levenshtein.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
y=['<bos>','I','very','like','cats','<eos>'];delete=[False,False,True,False,False,False]
y=[a for a,d in zip(y,delete) if not d];out=[]
for j,a in enumerate(y):
 out.append(a)
 if j==1:out.append('<mask>')
assert out==['<bos>','I','<mask>','like','cats','<eos>']
print('edited draft:',out)
```

## Câu hỏi và ablation cần tự trả lời

Cho noisy drafts có insertion/deletion/substitution riêng; đo iterations, edit F1 và final quality. Thiết kế termination khi hai heads tạo chu kỳ thay vì chỉ maxsteps.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1905.11006)
- [PDF gốc](https://arxiv.org/pdf/1905.11006)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-seq2seq](../../projects/nlp-seq2seq/README.md) và chạy [notebook từng bước](../../projects/nlp-seq2seq/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
