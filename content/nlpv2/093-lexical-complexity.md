# Lexical complexity prediction: ordinal difficulty và context

> NLPV2 · 093/100 · Language science and grounded evaluation

## Vấn đề nghiên cứu

Lexical complexity đo mức khó của một word hoặc MWE trong context đối với một nhóm readers. Nó không đồng nhất với độ dài hay frequency và không là một mức khó khách quan cho mọi người.

## Vì sao phương pháp tiếp theo xuất hiện?

CompLex/SemEval2021 Task1 chuyển từ binary complex-word identification sang graded prediction, tách single words và MWEs. Taskpaper cung cấp target và protocol; contextual span regressor dưới đây là study baseline, không gán là top solution.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Đánh dấu target span, pool đủ các tokens của span và context, rồi nối lexical/psycholinguistic features nếu rules cho phép. Regression dự đoán mean annotation; hướng nâng cấp là ordinal distribution hoặc uncertainty để giữ rater disagreement. MWEs không chỉ lấy first token. Feature normalization và lexical statistics phải fit trên nguồn được phép.

```math
\hat c=\sigma(g([h_{span};h_{context};f_{lexical}])),\quad L=(\hat c-c)^2
```

Pearson đo tương quan nhưng chưa đủ đánh giá calibration, nên thêm MAE/RMSE. Reader population và domain shift thay label function. Word overlap giữa train/test có thể làm model nhớ difficulty của từ thay vì đọc context; cần unseen-word/domain tests.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Đoạn trích phương pháp gốc: Lexical complexity prediction: ordinal difficulty và context](../../docs/assets/papers-v2/nlpv2-093.webp)

*Đoạn trích phương pháp gốc · Method excerpt · trang PDF 3. [Mở PDF nguồn](https://aclanthology.org/2021.semeval-1.1.pdf#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc Likert annotations, single-word/MWE subtasks và domain composition. Đoạn phương pháp trích không phải sơ đồ top solution.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab target-span pooling cho một từ và cụm nhiều từ, rồi bounded regression head.

Chạy: `python examples/nlpv2/093-lexical-complexity.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
h=torch.randn(2,8,24);span=torch.tensor([[0,0,1,0,0,0,0,0],[0,0,0,1,1,1,0,0]]).bool();pooled=(h*span[:,:,None]).sum(1)/span.sum(1,keepdim=True)
y=nn.Linear(24,1)(pooled).sigmoid();assert y.shape==(2,1)
print('single/multiword complexity prediction:',y.flatten().tolist())
```

## Câu hỏi và ablation cần tự trả lời

So frequency-only, target-only, context-only và combined. Tách unseen words/domains, kiểm tra MSE so với ordinal objective có rater uncertainty.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://aclanthology.org/2021.semeval-1.1.pdf)
- [PDF gốc](https://aclanthology.org/2021.semeval-1.1.pdf)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-regression](../../projects/nlp-regression/README.md) và chạy [notebook từng bước](../../projects/nlp-regression/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
