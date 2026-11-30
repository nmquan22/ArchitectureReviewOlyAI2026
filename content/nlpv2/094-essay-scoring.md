# Automated essay scoring và ordinal quality modeling

> NLPV2 · 094/100 · Language science and grounded evaluation

## Vấn đề nghiên cứu

Essay scoring là chấm chất lượng theo rubric và thường có thứ tự ordinal. Topic và length có thể dự đoán score nhưng chưa chứng minh mô hình hiểu lập luận hoặc coherence.

## Vì sao phương pháp tiếp theo xuất hiện?

Neural AES của Taghipour–Ng2016 thay handcrafted features bằng CNN/RNN representations và pooling. Hierarchical sentence/document encoding hay rubric heads là các bước phát triển có thể thử, không tự gán mọi extension cho paper gốc.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Embed words, optional convolution rồi recurrent encoder; pool hidden states và score head. Normalize score theo prompt/range khi train, map lại đúng scale khi evaluate. Nếu dùng ordinal thresholds phải giữ monotonicity. Inputs không được chứa score, teacher feedback hoặc metadata tiết lộ label.

```math
\hat s=s_{min}+(s_{max}-s_{min})\sigma(g(h_{essay}))
```

QWK có trọng số ordinal, khác Pearson và MSE; rounding/clamping và prompt ranges ảnh hưởng kết quả. Writer/prompt-disjoint split khó hơn random split. Cần length-only và reordered-essay controls để phát hiện shortcut. Một score cao chưa chứng minh chấm rubric đúng như người.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Automated essay scoring và ordinal quality modeling](../../docs/assets/papers-v2/nlpv2-094.webp)

*Hình gốc · Figure 1 · trang PDF 4. [Mở PDF nguồn](https://aclanthology.org/D16-1193.pdf#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Figure network có convolution, recurrent layer, pooling và score. Đọc per-prompt normalization trước khi so số QWK.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab tính quadratic weighted kappa từ confusion matrix; không đưa ra kết quả model AES.

Chạy: `python examples/nlpv2/094-essay-scoring.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
conf=torch.tensor([[8.,1.,0.],[1.,7.,1.],[0.,1.,9.]]);n=conf.sum();obs=conf/n;exp=conf.sum(1)[:,None]*conf.sum(0)[None,:]/n**2
idx=torch.arange(3.);w=(idx[:,None]-idx[None,:]).square()/4;kappa=1-(w*obs).sum()/(w*exp).sum()
assert 0<kappa<1
print('quadratic weighted kappa:',kappa.item())
```

## Câu hỏi và ablation cần tự trả lời

Length-only, truncation và sentence reorder controls. Tách prompt/writer, so score tổng với rubric heads và mức đồng thuận giữa người chấm.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://aclanthology.org/D16-1193.pdf)
- [PDF gốc](https://aclanthology.org/D16-1193.pdf)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project nlp-regression](../../projects/nlp-regression/README.md) và chạy [notebook từng bước](../../projects/nlp-regression/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
