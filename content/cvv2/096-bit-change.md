# Remote-sensing change detection và semantic token interaction

> CVV2 · 096/100 · Scientific and structured vision

## Vấn đề nghiên cứu

Remote-sensing change detection so ảnh hai thời điểm cần bỏ illumination/season/camera differences và tập trung structural changes. Pixel differencing nhầm nuisance thành change.

## Vì sao phương pháp tiếp theo xuất hiện?

Siamese CNN subtraction→BIT bitemporal semantic tokens và transformer context. Tokenizer gom feature maps thành ít semantic tokens, encoder trao đổi context giữa times, decoder chiếu tokens ngược dense features.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Shared CNN tạo two feature maps. Learned spatial attention weights pool thành K semantic tokens/time; concat tokens và positional/time encoding vào Transformer encoder. Cross-attentive decoder dùng pixels queries và context tokens để refine dense maps; difference + head ra binary change. Small K giảm global attention cost nhưng có thể bỏ tiny changes.

```math
T=A(F)F,\quad \tilde F=\operatorname{CrossAttn}(Q=F,K=T^*,V=T^*),\quad P=\sigma(g(|\tilde F_1-\tilde F_2|))
```

Co-registration errors tạo boundary false positives; augment phải áp cùng geometric transform lên hai ảnh+mask. Split theo geographical area để tránh neighboring tile leakage. F1/IoU sensitivity class imbalance và boundary errors, report small changes/season shifts. Lab semantic token pooling.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Remote-sensing change detection và semantic token interaction](../../docs/assets/papers-v2/cvv2-096.webp)

*Hình gốc · Fig. 2 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2103.00208#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Figure2 CNN→semantic tokenizer→transformer encoder/decoder→change head. Hai thời điểm phải giữ correspondence trước khi semantic context tổng hợp.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Lab learned spatial weights normalized over pixels rồi K-token aggregation.

Chạy: `python examples/cvv2/096-bit-change.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
f=torch.randn(2,36,16);att=nn.Linear(16,4)(f).transpose(1,2).softmax(-1);tokens=att@f
assert tokens.shape==(2,4,16) and torch.allclose(att.sum(-1),torch.ones(2,4))
print('pixels→semantic tokens:',f.shape[1],tokens.shape[1])
```

## Câu hỏi và ablation cần tự trả lời

Token count sweep and CNN-only baseline; stress subpixel registration error và seasonal no-change pairs. Geographic holdout, same augment across paired images.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2103.00208)
- [PDF gốc](https://arxiv.org/pdf/2103.00208)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-change](../../projects/cv-change/README.md) và chạy [notebook từng bước](../../projects/cv-change/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
