# Token merging: correspondence, mass và attention efficiency

> CVV2 · 009/100 · Representation learning

## Vấn đề nghiên cứu

ViT xử lý nhiều tokens trùng lặp vì vùng ảnh đồng nhất. Token merging giảm compute bằng cách gộp các tokens gần nhau trong feature space, khác bỏ token hoàn toàn.

## Vì sao phương pháp tiếp theo xuất hiện?

Giữ mọi patch ở mọi layer → prune token ít quan trọng nhưng mất thông tin → merge token tương tự để giữ aggregate content → theo dõi token mass để attention không đối xử token lớn như một patch đơn.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

ToMe dùng matching giữa hai tập tokens với similarity từ attention keys rồi merge các cặp tốt. Feature trung bình có trọng số theo số patches đã gộp. Token size có thể tham gia attention qua log-size bias. Matching thường detach; feature aggregation vẫn differentiable. Không cần materialize một clustering lặp tốn kém ở mọi layer.

```math
h_{merge}=\frac{s_ah_a+s_bh_b}{s_a+s_b},\quad A=\operatorname{softmax}(QK^T/\sqrt d+\log s_{key})
```

Đối với classification, merge object/background có thể ít ảnh hưởng hơn dense prediction nơi spatial mapping quan trọng. Speedup phụ thuộc schedule merging, batch và implementation gather/scatter, không chỉ token count lý thuyết.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Token merging: correspondence, mass và attention efficiency](../../docs/assets/papers-v2/cvv2-009.webp)

*Hình gốc · Figure 1 · trang PDF 3. [Mở PDF nguồn](https://arxiv.org/pdf/2210.09461#page=3). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Nhìn bước bipartite matching, bước gather/merge và size propagation. Các patches cùng màu trong visualization là kết quả merging, không phải semantic labels.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Kiểm tra weighted merge bảo toàn tổng feature mass; sau nhiều lần merge, trung bình không trọng số sẽ bias về tokens đã đại diện ít patches.

Chạy: `python examples/cvv2/009-token-merging.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
a=torch.randn(2,8,requires_grad=True); b=torch.randn(2,8,requires_grad=True)
sa=torch.tensor([[1.],[4.]]); sb=torch.tensor([[3.],[2.]])
merged=(sa*a+sb*b)/(sa+sb)
assert torch.allclose(merged*(sa+sb),sa*a+sb*b,atol=1e-6)
loss=merged.square().mean(); loss.backward()
print('token masses',(sa+sb).flatten().tolist())
```

## Câu hỏi và ablation cần tự trả lời

So prune và merge ở cùng token budget. Với dense task, cần khôi phục spatial positions và loss mapping theo cách nào?

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2210.09461)
- [PDF gốc](https://arxiv.org/pdf/2210.09461)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-classification](../../projects/cv-classification/README.md) và chạy [notebook từng bước](../../projects/cv-classification/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
