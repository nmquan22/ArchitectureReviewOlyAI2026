# AI-text forensics dưới domain, decoding và adversarial shift

> NLPV2 · 084/100 · Forensics, privacy and interpretability

## Vấn đề nghiên cứu

Một detector có thể rất tốt trên cùng generator/domain nhưng thất bại khi decoding hoặc cách sửa văn đổi. Random split của một nguồn không đủ đo khả năng tổng quát.

## Vì sao phương pháp tiếp theo xuất hiện?

RAID tổ chức benchmark theo generator, domain, decoding strategy, repetition penalty và attacks. Chủ đề này tập trung thiết kế evaluation cho forensic; paper benchmark không đưa ra một architecture thắng mọi phân bố.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Giữ checkpoint và threshold cố định theo validation được phép dùng. Tạo các nhóm test theo generator family, domain và kiểu attack; giữ các human controls tương ứng. Báo macro average, worst group và TPR ở FPR thấp. Lưu cả văn bản gốc và sau biến đổi để audit preprocessing, spelling changes, homoglyphs và paraphrase.

```math
\mathrm{RobustTPR}=\min_{g\in\mathcal G}\mathrm{TPR}_g(\tau),\quad \tau\text{ fixed by validation FPR}
```

Tune threshold riêng từng nhóm trên test tạo kết quả quá lạc quan. Macro average có thể che một nhóm detector hoàn toàn không dùng được; AUROC cũng có thể che TPR thấp ở operating point thực tế. Cần nêu nguồn dữ liệu, phiên bản benchmark và preprocessing.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: AI-text forensics dưới domain, decoding và adversarial shift](../../docs/assets/papers-v2/nlpv2-084.webp)

*Hình gốc · Figure 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2405.07940#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Các ô models, domains và attacks trong hình là các trục đánh giá, không phải các nhánh của một ensemble network.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab gộp TPR theo nhóm ở cùng threshold, cho thấy average che failure; chưa chạy dữ liệu RAID thật.

Chạy: `python examples/nlpv2/084-raid.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
scores=torch.tensor([.9,.8,.2,.1,.95,.85]);group=torch.tensor([0,0,1,1,2,2]);tau=.5
recalls=torch.stack([(scores[group==g]>=tau).float().mean() for g in range(3)])
assert recalls.min()==0 and recalls.mean()>0
print('pergroup/macro/worstTPR:',recalls.tolist(),recalls.mean().item(),recalls.min().item())
```

## Câu hỏi và ablation cần tự trả lời

Giữ lại một generator/domain hoàn toàn chưa thấy để test. Báo false positives theo loại văn người, người viết không bản ngữ và độ dài; không tune threshold trên test.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2405.07940)
- [PDF gốc](https://arxiv.org/pdf/2405.07940)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-boundaries](../../projects/nlp-boundaries/README.md) và chạy [notebook từng bước](../../projects/nlp-boundaries/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
