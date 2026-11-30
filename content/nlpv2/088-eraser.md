# Rationale extraction và faithfulness của explanations

> NLPV2 · 088/100 · Forensics, privacy and interpretability

## Vấn đề nghiên cứu

Rationale nhìn hợp lý không chứng minh mô hình dựa vào nó. Cần tách mức trùng annotation của người với faithfulness đối với hành vi dự đoán.

## Vì sao phương pháp tiếp theo xuất hiện?

ERASER đưa ra benchmark rationale và các kiểm tra comprehensiveness, sufficiency. Một selector có thể được học chung với classifier hoặc tạo hậu xử lý; mỗi setting cần nêu nguồn supervision.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Plausibility dùng overlap/F1/AUPRC với annotation. Comprehensiveness đo điểm dự đoán giảm khi bỏ rationale; sufficiency đo mức giảm khi chỉ giữ rationale. Hai can thiệp này tạo inputs khác nhau và có thể ngoài phân bố train. Độ dài rationale, cách mask và baseline phải nhất quán. Người gán nhãn có thể chọn nhiều rationale hợp lệ.

```math
Comp=p(y|x)-p(y|x\setminus r),\quad Suff=p(y|x)-p(y|r)
```

Comprehensiveness cao và sufficiency drop thấp hỗ trợ faithfulness theo can thiệp đã chọn, chưa chứng minh cơ chế nhân quả nội bộ. Rationale dài có lợi thế không công bằng, nên giữ budget. Không so model có gold rationale supervision với model không có mà bỏ qua chênh lệch resource.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Rationale extraction và faithfulness của explanations](../../docs/assets/papers-v2/nlpv2-088.webp)

*Hình gốc · Figure 2 · trang PDF 6. [Mở PDF nguồn](https://arxiv.org/pdf/1911.03429#page=6). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Hình bỏ rationale và chỉ giữ rationale minh họa hai can thiệp riêng. Số token được highlight không phải faithfulness score.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab tính hai metric từ xác suất tổng hợp; chưa huấn luyện selector hay classifier.

Chạy: `python examples/nlpv2/088-eraser.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
full=torch.tensor([.9,.8]);removed=torch.tensor([.3,.75]);only=torch.tensor([.85,.4]);comp=full-removed;suff=full-only
assert comp[0]>comp[1] and suff[0]<suff[1]
print('comprehensiveness (higher) / sufficiencydrop (lower):',comp.tolist(),suff.tolist())
```

## Câu hỏi và ablation cần tự trả lời

So với rationale ngẫu nhiên cùng độ dài; thử các cách mask ít làm input lệch phân bố. Báo plausibility và faithfulness riêng.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/1911.03429)
- [PDF gốc](https://arxiv.org/pdf/1911.03429)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-classification](../../projects/nlp-classification/README.md) và chạy [notebook từng bước](../../projects/nlp-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
