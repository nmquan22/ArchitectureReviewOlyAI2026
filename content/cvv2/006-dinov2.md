# Curated data và dense features trong visual foundation encoders

> CVV2 · 006/100 · Representation learning

## Vấn đề nghiên cứu

DINOv2 là bài học về hệ thống representation lớn: kiến trúc và objective chỉ là một phần; dữ liệu curated và distillation quyết định phạm vi feature transfer.

## Vì sao phương pháp tiếp theo xuất hiện?

Pretrain trên một bộ ảnh chuẩn → thu thập dữ liệu lớn hơn nhưng noisy/duplicate → curate qua embeddings và retrieval → kết hợp global/patch objectives, regularization và distill xuống models nhỏ.

## Cơ chế: biến nào được học, thông tin đi qua đâu?

Pipeline dữ liệu dùng một encoder ánh xạ ảnh, nearest-neighbor retrieval tới nguồn curated và dedup để xây tập pretraining. Encoder học global class-token và local patch objectives. Head phục vụ loss có thể bị bỏ khi lấy feature. Vì cấu hình teacher lớn có thể rất tốn compute, học inference interface của frozen features khác việc tái tạo toàn pretraining.

```math
H(x)=[h_{CLS},h_1,\ldots,h_N],\quad s(q,d)=\operatorname{norm}(h_{CLS}^q)^T\operatorname{norm}(h_{CLS}^d)
```

PCA patch colors là phép trực quan hóa feature, không phải nhãn semantic được đảm bảo. Pretraining contamination và distribution coverage phải được xem khi đánh giá transfer. So models cùng objective nhưng khác data chưa cô lập architecture.

## Đọc hình gốc trong paper

<!-- FIGURE_START -->
![Hình gốc: Curated data và dense features trong visual foundation encoders](../../docs/assets/papers-v2/cvv2-006.webp)

*Hình gốc · Figure 3 · trang PDF 4. [Mở PDF nguồn](https://arxiv.org/pdf/2304.07193#page=4). Bản quyền thuộc tác giả/nhà xuất bản; cắt từ paper để đọc và bình luận. Tọa độ vùng cắt được lưu trong `research/v2/figures.json`.*
<!-- FIGURE_END -->

Đọc sơ đồ curation để xem “retrieval để chọn data” khác “retrieval downstream” thế nào. Ở hình PCA, nhìn correspondence giữa part regions, đừng đọc mỗi màu là một object class.

## Mini-lab: cô lập cơ chế để hiểu và kiểm chứng

Thử PCA/SVD trên patch embeddings để đọc hình paper đúng nghĩa: dấu và rotation của principal components không là semantic category IDs. Mini-lab không tải DINOv2 weights.

Chạy: `python examples/cvv2/006-dinov2.py`. Đây là thí nghiệm cơ chế, không phải reproduction đầy đủ hoặc benchmark của paper.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
patches=torch.randn(3,16,12)
x=patches.reshape(-1,12); x=x-x.mean(0)
u,s,vh=torch.linalg.svd(x,full_matrices=False)
rgb=(x@vh[:3].T).reshape(3,4,4,3)
rgb=(rgb-rgb.amin())/(rgb.amax()-rgb.amin()).clamp_min(1e-6)
assert rgb.shape==(3,4,4,3)
print('PCA variance fractions',(s[:3].square()/s.square().sum()).tolist())
```

## Câu hỏi và ablation cần tự trả lời

Tách ba trục model/data/objective trong một bảng ablation. Giữ encoder frozen rồi so mean patch, CLS và concatenated features để đo ảnh hưởng pooling.

## Đọc tiếp từ nguồn gốc

- [Paper / project xuất phát](https://arxiv.org/abs/2304.07193)
- [PDF gốc](https://arxiv.org/pdf/2304.07193)

Các bước nâng cấp và mini-lab là phân tích phục vụ học; kết quả trong paper phụ thuộc dữ liệu, pretraining, compute và protocol của tác giả. Ngày tra nguồn: 30/11/2026.

<!-- PROJECT_START -->
## Project thực hành trên dữ liệu thật

Đọc [project cv-ssl](../../projects/cv-ssl/README.md) và chạy [notebook từng bước](../../projects/cv-ssl/practice.ipynb). Project ghi rõ baseline đã implement, schema dữ liệu, metric, train/checkpoint, inference không cần test labels và ablation. Mini-lab ở chương này tiếp tục chỉ cô lập cơ chế; các phương pháp paper ngoài baseline được ghi là bước nâng cấp cần kiểm chứng.
<!-- PROJECT_END -->
